/* Parameter validation for RMSNorm, causal depthwise conv1d, gated delta recurrence, and residual mix kernels. */
#ifndef DFM_M4_VALIDATE_INCLUDED
#error "Include only from c_src/dfm_metal4_plan_validate.inc"
#endif

static inline int dfm_m4_strided_width(
    uint32_t stride,
    uint32_t off,
    uint64_t logical_w,
    uint64_t *out_stride
) {
    if (stride == 0u) {
        if (off != 0u) return 0;
        *out_stride = logical_w;
        return 1;
    }
    uint64_t end = 0u;
    if (!dfm_m4_add_u64(off, logical_w, &end) || end > (uint64_t)stride) return 0;
    *out_stride = (uint64_t)stride;
    return 1;
}

static int32_t dfm_m4_validate_params_norm_recurrence(M4ParamValCtx *vc) {
    const M4KernelMeta *meta = vc->meta;
    const DfmM4Cmd *cmd = vc->cmd;
    uint64_t tg_total = vc->tg_total;
    const DfmM4ResolvedArg *rargs = vc->rargs;
    uint16_t rmask = vc->rmask;
    uint16_t wmask = vc->wmask;
    uint16_t full_wmask = vc->full_wmask;
    uint64_t req = 0u;
    uint64_t eb = meta->elem_bytes;
    uint16_t kid = cmd->kernel_id;
    uint64_t *out_read_bytes = vc->read_bytes;
    uint64_t *out_write_bytes = vc->write_bytes;

    switch (meta->family) {
        case M4_FAM_RMS_NORM: {
            M4RmsNormParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (tg_total != 256u || p.rows == 0u || p.cols == 0u ||
                cmd->grid[0] != p.rows || cmd->grid[1] != 1u || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            if (!dfm_m4_mul3_u64(p.rows, p.cols, eb, &req)) return DFM_M4_E_BOUNDS;
            if (meta->is_inplace) {
                rmask |= (uint16_t)(1u << 2);
                out_read_bytes[2] = req;
            } else {
                if (!dfm_m4_need_buf(&rargs[0], req, eb)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 0);
                out_read_bytes[0] = req;
            }
            if (p.has_gamma) {
                uint64_t greq = 0;
                if (!dfm_m4_mul_u64(p.cols, eb, &greq) || !dfm_m4_need_buf(&rargs[1], greq, eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)(1u << 1);
                out_read_bytes[1] = greq;
            }
            if (!dfm_m4_need_buf(&rargs[2], req, eb)) return DFM_M4_E_BOUNDS;
            full_wmask |= (uint16_t)(1u << 2);
            out_write_bytes[2] = req;
            break;
        }
        case M4_FAM_CAUSAL_DEPTHWISE_CONV1D: {
            M4Conv1dDwParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (cmd->tg[0] != 256u || cmd->tg[1] != 1u || cmd->tg[2] != 1u ||
                p.b == 0u || p.t == 0u || p.c == 0u ||
                (p.flags & ~0x3Fu) != 0u || p.pad1 != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            int has_mask = (p.flags & 4u) != 0u;
            int tree_verify = (p.flags & 16u) != 0u;
            int commit_path = (p.flags & 32u) != 0u;
            if ((has_mask + tree_verify + commit_path) > 1) {
                return DFM_M4_E_BOUNDS;
            }

            uint64_t x_stride = (p.x_tok_stride == 0u) ? (uint64_t)p.c : (uint64_t)p.x_tok_stride;
            if (p.x_tok_stride == 0u && p.x_off != 0u) return DFM_M4_E_BOUNDS;
            uint64_t x_end = 0u;
            if (!dfm_m4_add_u64(p.x_off, p.c, &x_end) || x_end > x_stride) {
                return DFM_M4_E_BOUNDS;
            }

            uint64_t bc = 0u, gx_tot = 0u;
            if (!dfm_m4_mul_u64(p.b, p.c, &bc) || bc > UINT32_MAX) return DFM_M4_E_BOUNDS;
            uint64_t gx_need = dfm_m4_ceil_div_u64(bc, 256u);
            if (!dfm_m4_mul_u64(gx_need, 256u, &gx_tot) || gx_tot > UINT32_MAX ||
                cmd->grid[0] != gx_need || cmd->grid[1] == 0u || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }

            uint64_t bt = 0u, x_bytes = 0u;
            if (!dfm_m4_mul_u64(p.b, p.t, &bt) ||
                !dfm_m4_mul3_u64(bt, x_stride, eb, &x_bytes) ||
                !dfm_m4_need_buf(&rargs[0], x_bytes, eb)) {
                return DFM_M4_E_BOUNDS;
            }

            if (commit_path) {
                if (cmd->grid[1] != 1u ||
                    (p.flags & ~32u) != 0u ||
                    p.ksz != 0u || p.dil != 0u || p.out_tok_stride != 0u ||
                    p.state_rows == 0u || p.state_rows > 1024u ||
                    p.max_accept == 0u || p.max_accept > 32u) {
                    return DFM_M4_E_BOUNDS;
                }
                uint64_t path_bytes = ((uint64_t)p.max_accept + 1u) * 4u;
                uint64_t st_bytes = 0u;
                if (!dfm_m4_mul4_u64(p.b, p.state_rows, p.c, eb, &st_bytes) ||
                    !dfm_m4_need_buf(&rargs[3], path_bytes, 4u) ||
                    !dfm_m4_need_buf(&rargs[4], st_bytes, eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)((1u << 0) | (1u << 3) | (1u << 4));
                out_read_bytes[0] = x_bytes;
                out_read_bytes[3] = path_bytes;
                out_read_bytes[4] = st_bytes;
                /* state_rw (4) is partial RW (accept_len == 0 is a no-op); defined by preceding COPY_BYTES. */
                wmask = (uint16_t)(1u << 4);
                break;
            }

            if (p.ksz == 0u || p.ksz > 8u || p.dil == 0u ||
                ((p.flags & 8u) != 0u && (p.flags & 1u) == 0u) ||
                p.max_accept != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t exp_sr = 0u;
            if (!dfm_m4_mul_u64((uint64_t)(p.ksz - 1u), p.dil, &exp_sr) ||
                exp_sr != (uint64_t)p.state_rows) {
                return DFM_M4_E_BOUNDS;
            }
            if (has_mask || tree_verify) {
                if (cmd->grid[1] != 1u) return DFM_M4_E_BOUNDS;
            } else {
                if (cmd->grid[1] > p.t) return DFM_M4_E_BOUNDS;
                if (cmd->grid[1] > 1u &&
                    dfm_m4_ceil_div_u64(p.t, cmd->grid[1]) < (uint64_t)p.state_rows) {
                    return DFM_M4_E_BOUNDS;
                }
            }
            if (has_mask) {
                /* Masked path performs O(T * state_rows) state shifts per thread; bound work. */
                uint64_t mask_work = 0u;
                if (p.dil > 1024u ||
                    !dfm_m4_mul_u64(p.t, p.state_rows, &mask_work) ||
                    mask_work > 4194304u) {
                    return DFM_M4_E_BOUNDS;
                }
            }
            if (tree_verify) {
                if (p.t > 32u || p.dil > 1024u) {
                    return DFM_M4_E_BOUNDS;
                }
            }
            uint64_t out_stride = (p.out_tok_stride == 0u) ? (uint64_t)p.c : (uint64_t)p.out_tok_stride;
            if (out_stride < (uint64_t)p.c) return DFM_M4_E_BOUNDS;

            uint64_t w_bytes = 0u, y_bytes = 0u;
            if (!dfm_m4_mul3_u64(p.c, p.ksz, eb, &w_bytes) ||
                !dfm_m4_mul3_u64(bt, out_stride, eb, &y_bytes) ||
                !dfm_m4_need_buf(&rargs[1], w_bytes, eb) ||
                !dfm_m4_need_buf(&rargs[5], y_bytes, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)((1u << 0) | (1u << 1));
            out_read_bytes[0] = x_bytes;
            out_read_bytes[1] = w_bytes;
            if ((p.flags & 2u) != 0u) {
                uint64_t b_bytes = 0u;
                if (!dfm_m4_mul_u64(p.c, eb, &b_bytes) || !dfm_m4_need_buf(&rargs[2], b_bytes, eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)(1u << 2);
                out_read_bytes[2] = b_bytes;
            }
            if (has_mask) {
                if (!dfm_m4_need_buf(&rargs[3], bt, 1u)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 3);
                out_read_bytes[3] = bt;
            } else if (tree_verify) {
                uint64_t parents_bytes = (uint64_t)p.t * 4u;
                if (!dfm_m4_need_buf(&rargs[3], parents_bytes, 4u)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 3);
                out_read_bytes[3] = parents_bytes;
            }
            wmask = (uint16_t)(1u << 5);
            if (p.state_rows > 0u) {
                uint64_t st_bytes = 0u;
                if (!dfm_m4_mul4_u64(p.b, p.state_rows, p.c, eb, &st_bytes) ||
                    !dfm_m4_need_buf(&rargs[4], st_bytes, eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)(1u << 4);
                out_read_bytes[4] = st_bytes;
                if (!tree_verify) {
                    wmask |= (uint16_t)(1u << 4);
                    full_wmask |= (uint16_t)(1u << 4);
                    out_write_bytes[4] = st_bytes;
                }
            }
            if (out_stride == (uint64_t)p.c) {
                full_wmask |= (uint16_t)(1u << 5);
                out_write_bytes[5] = y_bytes;
            }
            break;
        }
        case M4_FAM_RMS_NORM_EX: {
            M4RmsNormExParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (p.rows == 0u || p.cols == 0u || p.group_size == 0u ||
                p.group_size > (uint32_t)INT32_MAX ||
                (p.cols % p.group_size) != 0u ||
                (p.flags & ~0x3Fu) != 0u || p.gate_act > 3u ||
                p.pad2 != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            if (!dfm_m4_f32_is_nonneg_finite(p.eps_bits) ||
                !dfm_m4_f32_is_pos_finite(p.denom_bits) ||
                (p.gamma_shift_bits & 0x7F800000u) == 0x7F800000u) {
                return DFM_M4_E_BOUNDS;
            }
            uint32_t num_groups = p.cols / p.group_size;
            int has_gamma = (p.flags & 1u) != 0u;
            int has_preadd = (p.flags & 8u) != 0u;
            if (has_gamma) {
                if (p.gamma_groups != 1u && p.gamma_groups != num_groups) {
                    return DFM_M4_E_BOUNDS;
                }
            } else {
                if (p.gamma_groups != 0u || (p.flags & 6u) != 0u || p.gamma_shift_bits != 0u) {
                    return DFM_M4_E_BOUNDS;
                }
            }
            if (!has_preadd && (p.flags & 16u) != 0u) return DFM_M4_E_BOUNDS;
            if (p.gate_act == 0u && ((p.flags & 32u) != 0u || p.gate_row_stride != 0u || p.gate_off != 0u)) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t gate_stride = (uint64_t)p.cols;
            if (p.gate_act != 0u && !dfm_m4_strided_width(p.gate_row_stride, p.gate_off, p.cols, &gate_stride)) {
                return DFM_M4_E_BOUNDS;
            }

            uint64_t tg_need = (p.group_size <= 128u) ? 32u : 256u;
            uint64_t total_groups = 0u, gx_tot = 0u;
            if (!dfm_m4_mul_u64(p.rows, num_groups, &total_groups) ||
                total_groups > UINT32_MAX ||
                !dfm_m4_mul_u64(total_groups, tg_need, &gx_tot) ||
                gx_tot > UINT32_MAX ||
                tg_total != tg_need ||
                cmd->grid[0] != total_groups || cmd->grid[1] != 1u || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            if (!dfm_m4_mul3_u64(p.rows, p.cols, eb, &req)) return DFM_M4_E_BOUNDS;
            if (meta->is_inplace) {
                rmask |= (uint16_t)(1u << 4);
                out_read_bytes[4] = req;
            } else {
                if (!dfm_m4_need_buf(&rargs[0], req, eb)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 0);
                out_read_bytes[0] = req;
            }
            if (has_gamma) {
                uint64_t g_bytes = 0u;
                if (!dfm_m4_mul3_u64(p.gamma_groups, p.group_size, eb, &g_bytes) ||
                    !dfm_m4_need_buf(&rargs[1], g_bytes, eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)(1u << 1);
                out_read_bytes[1] = g_bytes;
            }
            if (p.gate_act != 0u) {
                uint64_t gate_bytes = 0u;
                if (!dfm_m4_mul3_u64(p.rows, gate_stride, eb, &gate_bytes) ||
                    !dfm_m4_need_buf(&rargs[2], gate_bytes, eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)(1u << 2);
                out_read_bytes[2] = gate_bytes;
            }
            if (has_preadd) {
                if (!dfm_m4_need_buf(&rargs[3], req, eb)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 3);
                out_read_bytes[3] = req;
            }
            if (!dfm_m4_need_buf(&rargs[4], req, eb)) return DFM_M4_E_BOUNDS;
            full_wmask |= (uint16_t)(1u << 4);
            out_write_bytes[4] = req;
            break;
        }
        case M4_FAM_GATED_DELTA_STEP: {
            M4GatedDeltaParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (p.b == 0u || p.t == 0u || p.hk == 0u || p.hv == 0u ||
                (p.hv % p.hk) != 0u ||
                p.dk < 32u || p.dk > 512u || (p.dk % 32u) != 0u || p.dv == 0u ||
                (p.flags & ~0x7Fu) != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            int norm_qk = (p.flags & 1u) != 0u;
            int decay_from_a = (p.flags & 2u) != 0u;
            int beta_from_b = (p.flags & 4u) != 0u;
            int beta_is_f32 = (p.flags & 8u) != 0u;
            int alog_is_f32 = (p.flags & 16u) != 0u;
            int has_mask = (p.flags & 32u) != 0u;
            int packed = (p.flags & 64u) != 0u;
            if (packed != (meta->aux0 != 0u)) return DFM_M4_E_BOUNDS;

            if (beta_from_b && beta_is_f32) return DFM_M4_E_BOUNDS;
            if (!decay_from_a && alog_is_f32) return DFM_M4_E_BOUNDS;
            if (norm_qk) {
                if (!dfm_m4_f32_is_nonneg_finite(p.qk_rms_eps_bits) ||
                    (p.q_scale_bits & 0x7F800000u) == 0x7F800000u ||
                    (p.k_scale_bits & 0x7F800000u) == 0x7F800000u) {
                    return DFM_M4_E_BOUNDS;
                }
            } else {
                if (p.qk_rms_eps_bits != 0u || p.q_scale_bits != 0u || p.k_scale_bits != 0u) {
                    return DFM_M4_E_BOUNDS;
                }
            }
            if (packed) {
                if (p.dk != 128u || (p.dv % 8u) != 0u || has_mask) return DFM_M4_E_BOUNDS;
            }
            uint64_t bhv = 0u, gx_need = 0u, gx_tot = 0u;
            uint64_t tg_need = 128u;
            gx_need = packed ? dfm_m4_ceil_div_u64(p.dv, 32u) : dfm_m4_ceil_div_u64(p.dv, 4u);
            if (!dfm_m4_mul_u64(p.b, p.hv, &bhv) || bhv > UINT32_MAX ||
                !dfm_m4_mul_u64(gx_need, tg_need, &gx_tot) || gx_tot > UINT32_MAX ||
                tg_total != tg_need ||
                cmd->grid[0] != gx_need || cmd->grid[1] != bhv || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }

            uint64_t hk_dk = 0u, hv_dv = 0u;
            uint64_t q_stride = 0u, k_stride = 0u, v_stride = 0u, g_stride = 0u, beta_stride = 0u;
            if (!dfm_m4_mul_u64(p.hk, p.dk, &hk_dk) ||
                !dfm_m4_mul_u64(p.hv, p.dv, &hv_dv) ||
                !dfm_m4_strided_width(p.q_tok_stride, p.q_off, hk_dk, &q_stride) ||
                !dfm_m4_strided_width(p.k_tok_stride, p.k_off, hk_dk, &k_stride) ||
                !dfm_m4_strided_width(p.v_tok_stride, p.v_off, hv_dv, &v_stride) ||
                !dfm_m4_strided_width(p.g_tok_stride, p.g_off, p.hv, &g_stride) ||
                !dfm_m4_strided_width(p.beta_tok_stride, p.beta_off, p.hv, &beta_stride)) {
                return DFM_M4_E_BOUNDS;
            }

            uint64_t bt = 0u, q_bytes = 0u, k_bytes = 0u, v_bytes = 0u, y_bytes = 0u;
            uint64_t g_bytes = 0u, beta_bytes = 0u, st_bytes = 0u;
            uint64_t g_eb = decay_from_a ? eb : 4u;
            uint64_t beta_eb = beta_is_f32 ? 4u : eb;
            if (!dfm_m4_mul_u64(p.b, p.t, &bt) ||
                !dfm_m4_mul3_u64(bt, q_stride, eb, &q_bytes) ||
                !dfm_m4_mul3_u64(bt, k_stride, eb, &k_bytes) ||
                !dfm_m4_mul3_u64(bt, v_stride, eb, &v_bytes) ||
                !dfm_m4_mul3_u64(bt, hv_dv, eb, &y_bytes) ||
                !dfm_m4_mul3_u64(bt, g_stride, g_eb, &g_bytes) ||
                !dfm_m4_mul3_u64(bt, beta_stride, beta_eb, &beta_bytes) ||
                !dfm_m4_mul4_u64(bhv, p.dv, p.dk, 4u, &st_bytes) ||
                !dfm_m4_need_buf(&rargs[0], q_bytes, eb) ||
                !dfm_m4_need_buf(&rargs[1], k_bytes, eb) ||
                !dfm_m4_need_buf(&rargs[2], v_bytes, eb) ||
                !dfm_m4_need_buf(&rargs[3], g_bytes, g_eb) ||
                !dfm_m4_need_buf(&rargs[4], beta_bytes, beta_eb) ||
                !dfm_m4_need_buf(&rargs[8], st_bytes, 4u) ||
                !dfm_m4_need_buf(&rargs[9], y_bytes, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)((1u << 0) | (1u << 1) | (1u << 2) | (1u << 3) | (1u << 4) | (1u << 8));
            out_read_bytes[0] = q_bytes;
            out_read_bytes[1] = k_bytes;
            out_read_bytes[2] = v_bytes;
            out_read_bytes[3] = g_bytes;
            out_read_bytes[4] = beta_bytes;
            out_read_bytes[8] = st_bytes;
            if (decay_from_a) {
                uint64_t alog_eb = alog_is_f32 ? 4u : eb;
                uint64_t alog_bytes = 0u, dt_bytes = 0u;
                if (!dfm_m4_mul_u64(p.hv, alog_eb, &alog_bytes) ||
                    !dfm_m4_mul_u64(p.hv, eb, &dt_bytes) ||
                    !dfm_m4_need_buf(&rargs[5], alog_bytes, alog_eb) ||
                    !dfm_m4_need_buf(&rargs[6], dt_bytes, eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)((1u << 5) | (1u << 6));
                out_read_bytes[5] = alog_bytes;
                out_read_bytes[6] = dt_bytes;
            }
            if (has_mask) {
                if (!dfm_m4_need_buf(&rargs[7], bt, 1u)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 7);
                out_read_bytes[7] = bt;
            }
            full_wmask |= (uint16_t)((1u << 8) | (1u << 9));
            out_write_bytes[8] = st_bytes;
            out_write_bytes[9] = y_bytes;
            break;
        }
        case M4_FAM_GDN_PRECOMPUTE: {
            M4GatedDeltaParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (p.b == 0u || p.t < 16u || p.hk == 0u || p.hv == 0u ||
                (p.hv % p.hk) != 0u || p.dk != 128u || p.dv == 0u || (p.dv % 16u) != 0u ||
                (p.flags & ~0x1Fu) != 0u || p.v_tok_stride != 0u || p.v_off != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            int norm_qk = (p.flags & 1u) != 0u;
            int decay_from_a = (p.flags & 2u) != 0u;
            int beta_from_b = (p.flags & 4u) != 0u;
            int beta_is_f32 = (p.flags & 8u) != 0u;
            int alog_is_f32 = (p.flags & 16u) != 0u;
            if (beta_from_b && beta_is_f32) return DFM_M4_E_BOUNDS;
            if (!decay_from_a && alog_is_f32) return DFM_M4_E_BOUNDS;
            if (norm_qk) {
                if (!dfm_m4_f32_is_nonneg_finite(p.qk_rms_eps_bits) ||
                    (p.q_scale_bits & 0x7F800000u) == 0x7F800000u ||
                    (p.k_scale_bits & 0x7F800000u) == 0x7F800000u) {
                    return DFM_M4_E_BOUNDS;
                }
            } else {
                if (p.qk_rms_eps_bits != 0u || p.q_scale_bits != 0u || p.k_scale_bits != 0u) {
                    return DFM_M4_E_BOUNDS;
                }
            }
            uint64_t num_chunks = dfm_m4_ceil_div_u64(p.t, 16u);
            uint64_t bhk = 0u, bhv = 0u, gx_tot = 0u;
            if (!dfm_m4_mul_u64(p.b, p.hk, &bhk) || bhk > UINT32_MAX ||
                !dfm_m4_mul_u64(p.b, p.hv, &bhv) || bhv > UINT32_MAX ||
                !dfm_m4_mul_u64(num_chunks, 128u, &gx_tot) || gx_tot > UINT32_MAX ||
                tg_total != 128u ||
                cmd->grid[0] != num_chunks || cmd->grid[1] != bhk || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t hk_dk = 0u;
            uint64_t q_stride = 0u, k_stride = 0u, g_stride = 0u, beta_stride = 0u;
            if (!dfm_m4_mul_u64(p.hk, 128u, &hk_dk) ||
                !dfm_m4_strided_width(p.q_tok_stride, p.q_off, hk_dk, &q_stride) ||
                !dfm_m4_strided_width(p.k_tok_stride, p.k_off, hk_dk, &k_stride) ||
                !dfm_m4_strided_width(p.g_tok_stride, p.g_off, p.hv, &g_stride) ||
                !dfm_m4_strided_width(p.beta_tok_stride, p.beta_off, p.hv, &beta_stride)) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t bt = 0u, q_bytes = 0u, k_bytes = 0u, g_bytes = 0u, beta_bytes = 0u;
            uint64_t kq_bytes = 0u, tm_bytes = 0u;
            uint64_t g_eb = decay_from_a ? eb : 4u;
            uint64_t beta_eb = beta_is_f32 ? 4u : eb;
            if (!dfm_m4_mul_u64(p.b, p.t, &bt) ||
                !dfm_m4_mul3_u64(bt, q_stride, eb, &q_bytes) ||
                !dfm_m4_mul3_u64(bt, k_stride, eb, &k_bytes) ||
                !dfm_m4_mul3_u64(bt, g_stride, g_eb, &g_bytes) ||
                !dfm_m4_mul3_u64(bt, beta_stride, beta_eb, &beta_bytes) ||
                !dfm_m4_mul3_u64(bhk, num_chunks, 8192u, &kq_bytes) ||
                !dfm_m4_mul3_u64(bhv, num_chunks, 2560u, &tm_bytes) ||
                !dfm_m4_need_buf(&rargs[0], q_bytes, eb) ||
                !dfm_m4_need_buf(&rargs[1], k_bytes, eb) ||
                !dfm_m4_need_buf(&rargs[2], g_bytes, g_eb) ||
                !dfm_m4_need_buf(&rargs[3], beta_bytes, beta_eb) ||
                !dfm_m4_need_buf(&rargs[6], kq_bytes, 8u) ||
                !dfm_m4_need_buf(&rargs[7], tm_bytes, 4u)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)((1u << 0) | (1u << 1) | (1u << 2) | (1u << 3));
            out_read_bytes[0] = q_bytes;
            out_read_bytes[1] = k_bytes;
            out_read_bytes[2] = g_bytes;
            out_read_bytes[3] = beta_bytes;
            if (decay_from_a) {
                uint64_t alog_eb = alog_is_f32 ? 4u : eb;
                uint64_t alog_bytes = 0u, dt_bytes = 0u;
                if (!dfm_m4_mul_u64(p.hv, alog_eb, &alog_bytes) ||
                    !dfm_m4_mul_u64(p.hv, eb, &dt_bytes) ||
                    !dfm_m4_need_buf(&rargs[4], alog_bytes, alog_eb) ||
                    !dfm_m4_need_buf(&rargs[5], dt_bytes, eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)((1u << 4) | (1u << 5));
                out_read_bytes[4] = alog_bytes;
                out_read_bytes[5] = dt_bytes;
            }
            full_wmask |= (uint16_t)((1u << 6) | (1u << 7));
            out_write_bytes[6] = kq_bytes;
            out_write_bytes[7] = tm_bytes;
            break;
        }
        case M4_FAM_GDN_SCAN: {
            M4GatedDeltaParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (p.b == 0u || p.t < 16u || p.hk == 0u || p.hv == 0u ||
                (p.hv % p.hk) != 0u || p.dk != 128u || p.dv == 0u || (p.dv % 16u) != 0u ||
                p.flags != 0u || p.qk_rms_eps_bits != 0u ||
                p.q_scale_bits != 0u || p.k_scale_bits != 0u ||
                p.q_tok_stride != 0u || p.q_off != 0u ||
                p.k_tok_stride != 0u || p.k_off != 0u ||
                p.g_tok_stride != 0u || p.g_off != 0u ||
                p.beta_tok_stride != 0u || p.beta_off != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t num_chunks = dfm_m4_ceil_div_u64(p.t, 16u);
            uint64_t bhk = 0u, bhv = 0u, gx_need = (uint64_t)(p.dv / 16u), gx_tot = 0u;
            if (!dfm_m4_mul_u64(p.b, p.hk, &bhk) || bhk > UINT32_MAX ||
                !dfm_m4_mul_u64(p.b, p.hv, &bhv) || bhv > UINT32_MAX ||
                !dfm_m4_mul_u64(gx_need, 64u, &gx_tot) || gx_tot > UINT32_MAX ||
                tg_total != 64u ||
                cmd->grid[0] != gx_need || cmd->grid[1] != bhv || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t hv_dv = 0u, v_stride = 0u;
            if (!dfm_m4_mul_u64(p.hv, p.dv, &hv_dv) ||
                !dfm_m4_strided_width(p.v_tok_stride, p.v_off, hv_dv, &v_stride)) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t bt = 0u, kq_bytes = 0u, tm_bytes = 0u, v_bytes = 0u, st_bytes = 0u, y_bytes = 0u;
            if (!dfm_m4_mul_u64(p.b, p.t, &bt) ||
                !dfm_m4_mul3_u64(bhk, num_chunks, 8192u, &kq_bytes) ||
                !dfm_m4_mul3_u64(bhv, num_chunks, 2560u, &tm_bytes) ||
                !dfm_m4_mul3_u64(bt, v_stride, eb, &v_bytes) ||
                !dfm_m4_mul4_u64(bhv, p.dv, 128u, 4u, &st_bytes) ||
                !dfm_m4_mul3_u64(bt, hv_dv, eb, &y_bytes) ||
                !dfm_m4_need_buf(&rargs[0], kq_bytes, 8u) ||
                !dfm_m4_need_buf(&rargs[1], tm_bytes, 4u) ||
                !dfm_m4_need_buf(&rargs[2], v_bytes, eb) ||
                !dfm_m4_need_buf(&rargs[3], st_bytes, 4u) ||
                !dfm_m4_need_buf(&rargs[4], y_bytes, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)((1u << 0) | (1u << 1) | (1u << 2) | (1u << 3));
            out_read_bytes[0] = kq_bytes;
            out_read_bytes[1] = tm_bytes;
            out_read_bytes[2] = v_bytes;
            out_read_bytes[3] = st_bytes;
            full_wmask |= (uint16_t)((1u << 3) | (1u << 4));
            out_write_bytes[3] = st_bytes;
            out_write_bytes[4] = y_bytes;
            break;
        }
        case M4_FAM_GATED_GROUP_MEAN: {
            M4GatedGroupMeanParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (tg_total != 128u || p.M == 0u || p.M > (uint32_t)INT32_MAX ||
                p.G == 0u || p.G > 64u || p.D == 0u || p.D > (uint32_t)INT32_MAX ||
                (p.flags & ~3u) != 0u || p.pad0 != 0u || p.pad1 != 0u || p.pad2 != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            if ((p.flags & 2u) != 0u) {
                int is_f16 = (kid == DFM_M4_K_GATED_GROUP_MEAN_F16);
                if (is_f16 ? !dfm_m4_f32_is_pos_normal_f16(p.out_div_bits)
                           : !dfm_m4_f32_is_pos_finite(p.out_div_bits)) {
                    return DFM_M4_E_BOUNDS;
                }
            } else if (p.out_div_bits != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t d_vec = dfm_m4_ceil_div_u64(p.D, 4u);
            uint64_t gx_need = dfm_m4_ceil_div_u64(d_vec, 128u);
            uint64_t gy_need = (p.M > 65535u) ? 65535u : (uint64_t)p.M;
            uint64_t gx_tot = 0u;
            if (!dfm_m4_mul_u64(gx_need, 128u, &gx_tot) || gx_tot > UINT32_MAX ||
                cmd->grid[0] != gx_need || cmd->grid[1] != gy_need || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t in_req = 0u, out_req = 0u;
            if (!dfm_m4_mul4_u64(p.M, p.G, p.D, eb, &in_req) ||
                !dfm_m4_mul3_u64(p.M, p.D, eb, &out_req) ||
                !dfm_m4_need_buf(&rargs[0], in_req, eb) ||
                !dfm_m4_need_buf(&rargs[1], in_req, eb) ||
                !dfm_m4_need_buf(&rargs[2], out_req, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)((1u << 0) | (1u << 1));
            out_read_bytes[0] = in_req;
            out_read_bytes[1] = in_req;
            full_wmask |= (uint16_t)(1u << 2);
            out_write_bytes[2] = out_req;
            break;
        }
        case M4_FAM_BCAST_GATED_ADD: {
            M4BcastGatedAddParams p;
            memcpy(&p, cmd->params, sizeof(p));
            uint64_t s_end = 0u;
            if (tg_total != 128u || p.M == 0u || p.M > (uint32_t)INT32_MAX ||
                p.G == 0u || p.G > 64u || p.D == 0u || p.D > (uint32_t)INT32_MAX ||
                !dfm_m4_add_u64(p.s_off, p.G, &s_end) || s_end > p.s_stride ||
                p.act_mode > 1u || (p.flags & ~1u) != 0u ||
                p.pad0 != 0u || p.pad1 != 0u || p.pad2 != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            if (p.act_mode == 1u) {
                int is_f16 = (kid == DFM_M4_K_BCAST_GATED_ADD_F16 ||
                              kid == DFM_M4_K_BCAST_GATED_ADD_F16_INPLACE);
                int f16_round = is_f16 && ((p.flags & 1u) != 0u);
                if ((f16_round ? !dfm_m4_f32_is_pos_normal_f16(p.scale_div_bits)
                               : !dfm_m4_f32_is_pos_finite(p.scale_div_bits)) ||
                    (f16_round ? !dfm_m4_f32_is_finite_f16(p.scale_mul_bits)
                               : ((p.scale_mul_bits & 0x7F800000u) == 0x7F800000u))) {
                    return DFM_M4_E_BOUNDS;
                }
            } else if (p.scale_div_bits != 0u || p.scale_mul_bits != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t d_vec = dfm_m4_ceil_div_u64(p.D, 4u);
            uint64_t gx_need = dfm_m4_ceil_div_u64(d_vec, 128u);
            uint64_t gy_need = (p.M > 65535u) ? 65535u : (uint64_t)p.M;
            uint64_t gx_tot = 0u;
            if (!dfm_m4_mul_u64(gx_need, 128u, &gx_tot) || gx_tot > UINT32_MAX ||
                cmd->grid[0] != gx_need || cmd->grid[1] != gy_need || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t bg_req = 0u, src_req = 0u, sc_req = 0u;
            if (!dfm_m4_mul4_u64(p.M, p.G, p.D, eb, &bg_req) ||
                !dfm_m4_mul3_u64(p.M, p.D, eb, &src_req) ||
                !dfm_m4_mul3_u64(p.M, p.s_stride, eb, &sc_req) ||
                !dfm_m4_need_buf(&rargs[1], src_req, eb) ||
                !dfm_m4_need_buf(&rargs[2], sc_req, eb) ||
                !dfm_m4_need_buf(&rargs[3], bg_req, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)((1u << 1) | (1u << 2));
            out_read_bytes[1] = src_req;
            out_read_bytes[2] = sc_req;
            if (meta->is_inplace) {
                rmask |= (uint16_t)(1u << 3);
                out_read_bytes[3] = bg_req;
            } else {
                if (!dfm_m4_need_buf(&rargs[0], bg_req, eb)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 0);
                out_read_bytes[0] = bg_req;
            }
            full_wmask |= (uint16_t)(1u << 3);
            out_write_bytes[3] = bg_req;
            break;
        }
        case M4_FAM_BCAST_GATED_ADD_RMS_NORM: {
            M4BcastGatedAddRmsNormParams p;
            memcpy(&p, cmd->params, sizeof(p));
            uint64_t s_end = 0u, mg = 0u, gx_tot = 0u;
            if (tg_total != 256u || p.M == 0u || p.G == 0u || p.G > 64u ||
                p.D == 0u || p.D > (uint32_t)INT32_MAX ||
                !dfm_m4_add_u64(p.s_off, p.G, &s_end) || s_end > p.s_stride ||
                p.act_mode > 1u || (p.flags & ~0xFu) != 0u ||
                !dfm_m4_f32_is_pos_finite(p.denom_bits) ||
                !dfm_m4_f32_is_nonneg_finite(p.eps_bits) ||
                (p.gamma_shift_bits & 0x7F800000u) == 0x7F800000u ||
                p.pad0 != 0u || p.pad1 != 0u || p.pad2 != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            if (p.act_mode == 1u) {
                int is_f16 = (kid == DFM_M4_K_BCAST_GATED_ADD_RMS_NORM_F16 ||
                              kid == DFM_M4_K_BCAST_GATED_ADD_RMS_NORM_F16_INPLACE);
                int f16_round = is_f16 && ((p.flags & 1u) != 0u);
                if ((f16_round ? !dfm_m4_f32_is_pos_normal_f16(p.scale_div_bits)
                               : !dfm_m4_f32_is_pos_finite(p.scale_div_bits)) ||
                    (f16_round ? !dfm_m4_f32_is_finite_f16(p.scale_mul_bits)
                               : ((p.scale_mul_bits & 0x7F800000u) == 0x7F800000u))) {
                    return DFM_M4_E_BOUNDS;
                }
            } else if (p.scale_div_bits != 0u || p.scale_mul_bits != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            int has_gamma = (p.flags & 2u) != 0u;
            if (has_gamma) {
                if (p.gamma_groups != 1u && p.gamma_groups != p.G) return DFM_M4_E_BOUNDS;
            } else if (p.gamma_groups != 0u || (p.flags & 12u) != 0u ||
                       p.gamma_shift_bits != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            if (!dfm_m4_mul_u64(p.M, p.G, &mg) || mg > UINT32_MAX ||
                !dfm_m4_mul_u64(mg, 256u, &gx_tot) || gx_tot > UINT32_MAX ||
                cmd->grid[0] != mg || cmd->grid[1] != 1u || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t bg_req = 0u, src_req = 0u, sc_req = 0u;
            if (!dfm_m4_mul4_u64(p.M, p.G, p.D, eb, &bg_req) ||
                !dfm_m4_mul3_u64(p.M, p.D, eb, &src_req) ||
                !dfm_m4_mul3_u64(p.M, p.s_stride, eb, &sc_req) ||
                !dfm_m4_need_buf(&rargs[1], src_req, eb) ||
                !dfm_m4_need_buf(&rargs[2], sc_req, eb) ||
                !dfm_m4_need_buf(&rargs[4], bg_req, eb) ||
                !dfm_m4_need_buf(&rargs[5], bg_req, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)((1u << 1) | (1u << 2));
            out_read_bytes[1] = src_req;
            out_read_bytes[2] = sc_req;
            if (has_gamma) {
                uint64_t g_req = 0u;
                if (!dfm_m4_mul3_u64(p.gamma_groups, p.D, eb, &g_req) ||
                    !dfm_m4_need_buf(&rargs[3], g_req, eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)(1u << 3);
                out_read_bytes[3] = g_req;
            }
            if (meta->is_inplace) {
                rmask |= (uint16_t)(1u << 4);
                out_read_bytes[4] = bg_req;
            } else {
                if (!dfm_m4_need_buf(&rargs[0], bg_req, eb)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 0);
                out_read_bytes[0] = bg_req;
            }
            full_wmask |= (uint16_t)((1u << 4) | (1u << 5));
            out_write_bytes[4] = bg_req;
            out_write_bytes[5] = bg_req;
            break;
        }
        case M4_FAM_GATED_DELTA_STEP_NORM: {
            M4GatedDeltaNormParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (p.b == 0u || p.hk == 0u || p.hv == 0u || (p.hv % p.hk) != 0u ||
                p.dk < 32u || p.dk > 256u || (p.dk % 32u) != 0u ||
                p.dv == 0u || p.dv > 256u ||
                (p.gd_flags & ~0x1Fu) != 0u || (p.norm_flags & ~0xFu) != 0u ||
                p.gate_act > 3u || p.pad0 != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            int norm_qk = (p.gd_flags & 1u) != 0u;
            int decay_from_a = (p.gd_flags & 2u) != 0u;
            int beta_from_b = (p.gd_flags & 4u) != 0u;
            int beta_is_f32 = (p.gd_flags & 8u) != 0u;
            int alog_is_f32 = (p.gd_flags & 16u) != 0u;
            if (beta_from_b && beta_is_f32) return DFM_M4_E_BOUNDS;
            if (!decay_from_a && alog_is_f32) return DFM_M4_E_BOUNDS;
            if (norm_qk) {
                if (!dfm_m4_f32_is_nonneg_finite(p.qk_rms_eps_bits) ||
                    (p.q_scale_bits & 0x7F800000u) == 0x7F800000u ||
                    (p.k_scale_bits & 0x7F800000u) == 0x7F800000u) {
                    return DFM_M4_E_BOUNDS;
                }
            } else if (p.qk_rms_eps_bits != 0u || p.q_scale_bits != 0u || p.k_scale_bits != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            if (!dfm_m4_f32_is_nonneg_finite(p.norm_eps_bits) ||
                !dfm_m4_f32_is_pos_finite(p.norm_denom_bits) ||
                (p.gamma_shift_bits & 0x7F800000u) == 0x7F800000u) {
                return DFM_M4_E_BOUNDS;
            }
            int has_gamma = (p.norm_flags & 1u) != 0u;
            if (has_gamma) {
                if (p.gamma_groups != 1u && p.gamma_groups != p.hv) return DFM_M4_E_BOUNDS;
            } else if (p.gamma_groups != 0u || (p.norm_flags & 6u) != 0u ||
                       p.gamma_shift_bits != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            if (p.gate_act == 0u && ((p.norm_flags & 8u) != 0u || p.gate_tok_stride != 0u || p.gate_off != 0u)) {
                return DFM_M4_E_BOUNDS;
            }

            uint64_t bhv = 0u;
            uint64_t tg_need = (p.dv >= 64u) ? 256u : 128u;
            if (!dfm_m4_mul_u64(p.b, p.hv, &bhv) || bhv > UINT32_MAX ||
                tg_total != tg_need ||
                cmd->grid[0] != 1u || cmd->grid[1] != bhv || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t hk_dk = 0u, hv_dv = 0u;
            uint64_t q_stride = 0u, k_stride = 0u, v_stride = 0u, g_stride = 0u, beta_stride = 0u, gate_stride = 0u;
            if (!dfm_m4_mul_u64(p.hk, p.dk, &hk_dk) ||
                !dfm_m4_mul_u64(p.hv, p.dv, &hv_dv) ||
                !dfm_m4_strided_width(p.q_tok_stride, p.q_off, hk_dk, &q_stride) ||
                !dfm_m4_strided_width(p.k_tok_stride, p.k_off, hk_dk, &k_stride) ||
                !dfm_m4_strided_width(p.v_tok_stride, p.v_off, hv_dv, &v_stride) ||
                !dfm_m4_strided_width(p.g_tok_stride, p.g_off, p.hv, &g_stride) ||
                !dfm_m4_strided_width(p.beta_tok_stride, p.beta_off, p.hv, &beta_stride) ||
                (p.gate_act != 0u && !dfm_m4_strided_width(p.gate_tok_stride, p.gate_off, hv_dv, &gate_stride))) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t q_bytes = 0u, k_bytes = 0u, v_bytes = 0u, y_bytes = 0u;
            uint64_t g_bytes = 0u, beta_bytes = 0u, st_bytes = 0u;
            uint64_t g_eb = decay_from_a ? eb : 4u;
            uint64_t beta_eb = beta_is_f32 ? 4u : eb;
            if (!dfm_m4_mul3_u64(p.b, q_stride, eb, &q_bytes) ||
                !dfm_m4_mul3_u64(p.b, k_stride, eb, &k_bytes) ||
                !dfm_m4_mul3_u64(p.b, v_stride, eb, &v_bytes) ||
                !dfm_m4_mul3_u64(bhv, p.dv, eb, &y_bytes) ||
                !dfm_m4_mul3_u64(p.b, g_stride, g_eb, &g_bytes) ||
                !dfm_m4_mul3_u64(p.b, beta_stride, beta_eb, &beta_bytes) ||
                !dfm_m4_mul4_u64(bhv, p.dv, p.dk, 4u, &st_bytes) ||
                !dfm_m4_need_buf(&rargs[0], q_bytes, eb) ||
                !dfm_m4_need_buf(&rargs[1], k_bytes, eb) ||
                !dfm_m4_need_buf(&rargs[2], v_bytes, eb) ||
                !dfm_m4_need_buf(&rargs[3], g_bytes, g_eb) ||
                !dfm_m4_need_buf(&rargs[4], beta_bytes, beta_eb) ||
                !dfm_m4_need_buf(&rargs[9], st_bytes, 4u) ||
                !dfm_m4_need_buf(&rargs[10], y_bytes, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)((1u << 0) | (1u << 1) | (1u << 2) | (1u << 3) | (1u << 4) | (1u << 9));
            out_read_bytes[0] = q_bytes;
            out_read_bytes[1] = k_bytes;
            out_read_bytes[2] = v_bytes;
            out_read_bytes[3] = g_bytes;
            out_read_bytes[4] = beta_bytes;
            out_read_bytes[9] = st_bytes;
            if (decay_from_a) {
                uint64_t alog_eb = alog_is_f32 ? 4u : eb;
                uint64_t alog_bytes = 0u, dt_bytes = 0u;
                if (!dfm_m4_mul_u64(p.hv, alog_eb, &alog_bytes) ||
                    !dfm_m4_mul_u64(p.hv, eb, &dt_bytes) ||
                    !dfm_m4_need_buf(&rargs[5], alog_bytes, alog_eb) ||
                    !dfm_m4_need_buf(&rargs[6], dt_bytes, eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)((1u << 5) | (1u << 6));
                out_read_bytes[5] = alog_bytes;
                out_read_bytes[6] = dt_bytes;
            }
            if (has_gamma) {
                uint64_t gam_bytes = 0u;
                if (!dfm_m4_mul3_u64(p.gamma_groups, p.dv, eb, &gam_bytes) ||
                    !dfm_m4_need_buf(&rargs[7], gam_bytes, eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)(1u << 7);
                out_read_bytes[7] = gam_bytes;
            }
            if (p.gate_act != 0u) {
                uint64_t gate_bytes = 0u;
                if (!dfm_m4_mul3_u64(p.b, gate_stride, eb, &gate_bytes) ||
                    !dfm_m4_need_buf(&rargs[8], gate_bytes, eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)(1u << 8);
                out_read_bytes[8] = gate_bytes;
            }
            full_wmask |= (uint16_t)((1u << 9) | (1u << 10));
            out_write_bytes[9] = st_bytes;
            out_write_bytes[10] = y_bytes;
            break;
        }
        case M4_FAM_GATED_DELTA_VERIFY_TREE: {
            M4GatedDeltaVerifyTreeParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (p.b == 0u || p.m == 0u || p.m > 32u || p.hk == 0u || p.hv == 0u ||
                (p.hv % p.hk) != 0u ||
                p.dk < 32u || p.dk > 512u || (p.dk % 32u) != 0u || p.dv == 0u ||
                (p.flags & ~0x1Fu) != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            int norm_qk = (p.flags & 1u) != 0u;
            int decay_from_a = (p.flags & 2u) != 0u;
            int beta_from_b = (p.flags & 4u) != 0u;
            int beta_is_f32 = (p.flags & 8u) != 0u;
            int alog_is_f32 = (p.flags & 16u) != 0u;
            if (beta_from_b && beta_is_f32) return DFM_M4_E_BOUNDS;
            if (!decay_from_a && alog_is_f32) return DFM_M4_E_BOUNDS;
            if (norm_qk) {
                if (!dfm_m4_f32_is_nonneg_finite(p.qk_rms_eps_bits) ||
                    (p.q_scale_bits & 0x7F800000u) == 0x7F800000u ||
                    (p.k_scale_bits & 0x7F800000u) == 0x7F800000u) {
                    return DFM_M4_E_BOUNDS;
                }
            } else if (p.qk_rms_eps_bits != 0u || p.q_scale_bits != 0u || p.k_scale_bits != 0u) {
                return DFM_M4_E_BOUNDS;
            }

            uint64_t bhv = 0u, gx_tot = 0u;
            uint64_t dv_tile = (p.dk == 128u && p.m <= 16u) ? 32u : 4u;
            uint64_t gx_need = dfm_m4_ceil_div_u64(p.dv, dv_tile);
            if (!dfm_m4_mul_u64(p.b, p.hv, &bhv) || bhv > UINT32_MAX ||
                !dfm_m4_mul_u64(gx_need, 128u, &gx_tot) || gx_tot > UINT32_MAX ||
                tg_total != 128u ||
                cmd->grid[0] != gx_need || cmd->grid[1] != bhv || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }

            uint64_t hk_dk = 0u, hv_dv = 0u;
            uint64_t q_stride = 0u, k_stride = 0u, v_stride = 0u, g_stride = 0u, beta_stride = 0u;
            if (!dfm_m4_mul_u64(p.hk, p.dk, &hk_dk) ||
                !dfm_m4_mul_u64(p.hv, p.dv, &hv_dv) ||
                !dfm_m4_strided_width(p.q_tok_stride, p.q_off, hk_dk, &q_stride) ||
                !dfm_m4_strided_width(p.k_tok_stride, p.k_off, hk_dk, &k_stride) ||
                !dfm_m4_strided_width(p.v_tok_stride, p.v_off, hv_dv, &v_stride) ||
                !dfm_m4_strided_width(p.g_tok_stride, p.g_off, p.hv, &g_stride) ||
                !dfm_m4_strided_width(p.beta_tok_stride, p.beta_off, p.hv, &beta_stride)) {
                return DFM_M4_E_BOUNDS;
            }

            uint64_t bm = 0u, q_bytes = 0u, k_bytes = 0u, v_bytes = 0u, qk_out_bytes = 0u, vy_out_bytes = 0u;
            uint64_t g_bytes = 0u, beta_bytes = 0u;
            uint64_t st_bytes = 0u, dtape_bytes = 0u, gtape_bytes = 0u;
            uint64_t parents_bytes = (uint64_t)p.m * 4u;
            uint64_t g_eb = decay_from_a ? eb : 4u;
            uint64_t beta_eb = beta_is_f32 ? 4u : eb;
            if (!dfm_m4_mul_u64(p.b, p.m, &bm) ||
                !dfm_m4_mul3_u64(bm, q_stride, eb, &q_bytes) ||
                !dfm_m4_mul3_u64(bm, k_stride, eb, &k_bytes) ||
                !dfm_m4_mul3_u64(bm, v_stride, eb, &v_bytes) ||
                !dfm_m4_mul3_u64(bm, hk_dk, eb, &qk_out_bytes) ||
                !dfm_m4_mul3_u64(bm, hv_dv, eb, &vy_out_bytes) ||
                !dfm_m4_mul3_u64(bm, g_stride, g_eb, &g_bytes) ||
                !dfm_m4_mul3_u64(bm, beta_stride, beta_eb, &beta_bytes) ||
                !dfm_m4_mul4_u64(bhv, p.dv, p.dk, 4u, &st_bytes) ||
                !dfm_m4_mul4_u64(bm, p.hv, p.dv, 4u, &dtape_bytes) ||
                !dfm_m4_mul3_u64(bm, p.hv, 4u, &gtape_bytes) ||
                !dfm_m4_need_buf(&rargs[0], q_bytes, eb) ||
                !dfm_m4_need_buf(&rargs[1], k_bytes, eb) ||
                !dfm_m4_need_buf(&rargs[2], v_bytes, eb) ||
                !dfm_m4_need_buf(&rargs[3], g_bytes, g_eb) ||
                !dfm_m4_need_buf(&rargs[4], beta_bytes, beta_eb) ||
                !dfm_m4_need_buf(&rargs[7], parents_bytes, 4u) ||
                !dfm_m4_need_buf(&rargs[8], st_bytes, 4u) ||
                !dfm_m4_need_buf(&rargs[9], vy_out_bytes, eb) ||
                !dfm_m4_need_buf(&rargs[10], dtape_bytes, 4u) ||
                !dfm_m4_need_buf(&rargs[11], qk_out_bytes, eb) ||
                !dfm_m4_need_buf(&rargs[12], gtape_bytes, 4u)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)((1u << 0) | (1u << 1) | (1u << 2) | (1u << 3) |
                                (1u << 4) | (1u << 7) | (1u << 8));
            out_read_bytes[0] = q_bytes;
            out_read_bytes[1] = k_bytes;
            out_read_bytes[2] = v_bytes;
            out_read_bytes[3] = g_bytes;
            out_read_bytes[4] = beta_bytes;
            out_read_bytes[7] = parents_bytes;
            out_read_bytes[8] = st_bytes;
            if (decay_from_a) {
                uint64_t alog_eb = alog_is_f32 ? 4u : eb;
                uint64_t alog_bytes = 0u, dt_bytes = 0u;
                if (!dfm_m4_mul_u64(p.hv, alog_eb, &alog_bytes) ||
                    !dfm_m4_mul_u64(p.hv, eb, &dt_bytes) ||
                    !dfm_m4_need_buf(&rargs[5], alog_bytes, alog_eb) ||
                    !dfm_m4_need_buf(&rargs[6], dt_bytes, eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)((1u << 5) | (1u << 6));
                out_read_bytes[5] = alog_bytes;
                out_read_bytes[6] = dt_bytes;
            }
            wmask = (uint16_t)((1u << 9) | (1u << 10) | (1u << 11) | (1u << 12));
            full_wmask = wmask;
            out_write_bytes[9] = vy_out_bytes;
            out_write_bytes[10] = dtape_bytes;
            out_write_bytes[11] = qk_out_bytes;
            out_write_bytes[12] = gtape_bytes;
            break;
        }
        case M4_FAM_GATED_DELTA_COMMIT_PATH: {
            M4GatedDeltaCommitPathParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (p.b == 0u || p.m == 0u || p.m > 32u || p.hk == 0u || p.hv == 0u ||
                (p.hv % p.hk) != 0u ||
                p.dk < 32u || p.dk > 512u || (p.dk % 32u) != 0u || p.dv == 0u ||
                p.max_accept == 0u || p.max_accept > 32u || p.pad0 != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t bhv = 0u, gx_tot = 0u;
            uint64_t gx_need = dfm_m4_ceil_div_u64(p.dv, 4u);
            if (!dfm_m4_mul_u64(p.b, p.hv, &bhv) || bhv > UINT32_MAX ||
                !dfm_m4_mul_u64(gx_need, 128u, &gx_tot) || gx_tot > UINT32_MAX ||
                tg_total != 128u ||
                cmd->grid[0] != gx_need || cmd->grid[1] != bhv || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t bm = 0u, ktape_bytes = 0u, dtape_bytes = 0u, gtape_bytes = 0u, st_bytes = 0u;
            uint64_t path_bytes = ((uint64_t)p.max_accept + 1u) * 4u;
            if (!dfm_m4_mul_u64(p.b, p.m, &bm) ||
                !dfm_m4_mul4_u64(bm, p.hk, p.dk, eb, &ktape_bytes) ||
                !dfm_m4_mul4_u64(bm, p.hv, p.dv, 4u, &dtape_bytes) ||
                !dfm_m4_mul3_u64(bm, p.hv, 4u, &gtape_bytes) ||
                !dfm_m4_mul4_u64(bhv, p.dv, p.dk, 4u, &st_bytes) ||
                !dfm_m4_need_buf(&rargs[0], ktape_bytes, eb) ||
                !dfm_m4_need_buf(&rargs[1], dtape_bytes, 4u) ||
                !dfm_m4_need_buf(&rargs[2], gtape_bytes, 4u) ||
                !dfm_m4_need_buf(&rargs[3], path_bytes, 4u) ||
                !dfm_m4_need_buf(&rargs[4], st_bytes, 4u)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)((1u << 0) | (1u << 1) | (1u << 2) | (1u << 3) | (1u << 4));
            out_read_bytes[0] = ktape_bytes;
            out_read_bytes[1] = dtape_bytes;
            out_read_bytes[2] = gtape_bytes;
            out_read_bytes[3] = path_bytes;
            out_read_bytes[4] = st_bytes;
            /* state_rw (4) is partial RW (accept_len == 0 is a no-op); defined by preceding COPY_BYTES. */
            wmask = (uint16_t)(1u << 4);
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
