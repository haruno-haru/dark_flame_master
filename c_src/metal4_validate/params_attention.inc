/* Parameter validation for FlashDecode, FlashGQA, and FlashPrefill attention kernels. */
#ifndef DFM_M4_VALIDATE_INCLUDED
#error "Include only from c_src/dfm_metal4_plan_validate.inc"
#endif

static int32_t dfm_m4_validate_params_attention(M4ParamValCtx *vc) {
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
        case M4_FAM_FLASH_DECODE_SPLIT: {
            M4FlashDecodeParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (tg_total != 128u || p.B == 0u || p.H_q == 0u || p.H_kv == 0u ||
                (p.H_q % p.H_kv) != 0u || p.S_q == 0u || p.D == 0u || p.D > 256u ||
                p.num_splits == 0u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t gx_need = 0;
            if (!dfm_m4_mul3_u64(p.B, p.H_kv, p.S_q, &gx_need) ||
                gx_need > UINT32_MAX ||
                cmd->grid[0] != gx_need || cmd->grid[1] != p.num_splits || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t q_bytes = 0, kv_bytes = 0, rows = 0;
            if (!dfm_m4_mul3_u64(p.B, p.H_q, p.S_q, &rows) ||
                !dfm_m4_mul3_u64(rows, p.D, eb, &q_bytes) ||
                !dfm_m4_mul4_u64(p.B, p.H_kv, p.S_kv, p.D, &kv_bytes) ||
                !dfm_m4_mul_u64(kv_bytes, eb, &kv_bytes)) {
                return DFM_M4_E_BOUNDS;
            }
            if (!dfm_m4_need_buf(&rargs[0], q_bytes, eb) ||
                !dfm_m4_need_buf(&rargs[1], kv_bytes, eb) ||
                !dfm_m4_need_buf(&rargs[2], kv_bytes, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)((1u << 0) | (1u << 1) | (1u << 2));
            out_read_bytes[0] = q_bytes;
            out_read_bytes[1] = kv_bytes;
            out_read_bytes[2] = kv_bytes;
            if ((p.flags & 2u) != 0u) {
                uint64_t m_bytes = 0;
                uint64_t mb = ((p.flags & 4u) != 0u) ? p.B : 1u;
                if (!dfm_m4_mul_u64(mb, p.S_kv, &m_bytes) || !dfm_m4_need_buf(&rargs[3], m_bytes, 1u)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)(1u << 3);
                out_read_bytes[3] = m_bytes;
            }
            if (p.num_splits == 1u) {
                wmask = (uint16_t)(1u << 6);
                if (!dfm_m4_need_buf(&rargs[6], q_bytes, eb)) return DFM_M4_E_BOUNDS;
                full_wmask |= (uint16_t)(1u << 6);
                out_write_bytes[6] = q_bytes;
            } else {
                wmask = (uint16_t)((1u << 4) | (1u << 5));
                uint64_t po_bytes = 0, pml_bytes = 0;
                if (!dfm_m4_mul4_u64(rows, p.num_splits, p.D, 4u, &po_bytes) ||
                    !dfm_m4_mul4_u64(rows, p.num_splits, 2u, 4u, &pml_bytes) ||
                    !dfm_m4_need_buf(&rargs[4], po_bytes, 16u) ||
                    !dfm_m4_need_buf(&rargs[5], pml_bytes, 4u)) {
                    return DFM_M4_E_BOUNDS;
                }
                full_wmask |= (uint16_t)((1u << 4) | (1u << 5));
                out_write_bytes[4] = po_bytes;
                out_write_bytes[5] = pml_bytes;
            }
            break;
        }
        case M4_FAM_FLASH_DECODE_COMBINE: {
            M4FlashDecodeParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (p.B == 0u || p.H_q == 0u || p.S_q == 0u || p.D == 0u || p.D > 256u || p.num_splits == 0u) {
                return DFM_M4_E_BOUNDS;
            }
            int fast_comb = (eb == 2u && p.D == 128u && p.num_splits <= 32u &&
                             (rargs[2].abs_offset & 7u) == 0u && (rargs[0].abs_offset & 15u) == 0u);
            if (!(tg_total == 128u || (fast_comb && tg_total == 32u))) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t rows = 0, po_bytes = 0, pml_bytes = 0, out_bytes = 0;
            if (!dfm_m4_mul3_u64(p.B, p.H_q, p.S_q, &rows) || rows > UINT32_MAX ||
                cmd->grid[0] != rows || cmd->grid[1] != 1u || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            if (!dfm_m4_mul4_u64(rows, p.num_splits, p.D, 4u, &po_bytes) ||
                !dfm_m4_mul4_u64(rows, p.num_splits, 2u, 4u, &pml_bytes) ||
                !dfm_m4_mul3_u64(rows, p.D, eb, &out_bytes) ||
                !dfm_m4_need_buf(&rargs[0], po_bytes, 16u) ||
                !dfm_m4_need_buf(&rargs[1], pml_bytes, 4u) ||
                !dfm_m4_need_buf(&rargs[2], out_bytes, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)((1u << 0) | (1u << 1));
            out_read_bytes[0] = po_bytes;
            out_read_bytes[1] = pml_bytes;
            full_wmask |= (uint16_t)(1u << 2);
            out_write_bytes[2] = out_bytes;
            break;
        }
        case M4_FAM_FLASH_PREFILL: {
            M4FlashPrefillParams p;
            memcpy(&p, cmd->params, sizeof(p));
            uint64_t D = meta->aux0;
            if (tg_total != 128u || p.B == 0u || p.H_q == 0u || p.H_kv == 0u ||
                (p.H_q % p.H_kv) != 0u || p.S_q == 0u || p.S_kv == 0u ||
                p.S_q > (uint32_t)INT32_MAX || p.S_kv > (uint32_t)INT32_MAX) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t q_stride = ((p.flags & 1u) != 0u) ? (uint64_t)p.H_q * D : D;
            uint64_t kv_stride = ((p.flags & 1u) != 0u) ? (uint64_t)p.H_kv * D : D;
            if (q_stride > (uint32_t)INT32_MAX || kv_stride > (uint32_t)INT32_MAX) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t bh = 0;
            uint64_t gx_need = dfm_m4_ceil_div_u64(p.S_q, 64u);
            if (!dfm_m4_mul_u64(p.B, p.H_q, &bh) || bh > UINT32_MAX ||
                cmd->grid[0] != gx_need || cmd->grid[1] != bh || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t q_bytes = 0, kv_bytes = 0;
            if (!dfm_m4_mul4_u64(bh, p.S_q, D, eb, &q_bytes) ||
                !dfm_m4_mul4_u64(p.B, p.H_kv, p.S_kv, D, &kv_bytes) ||
                !dfm_m4_mul_u64(kv_bytes, eb, &kv_bytes) ||
                !dfm_m4_need_buf(&rargs[0], q_bytes, eb) ||
                !dfm_m4_need_buf(&rargs[1], kv_bytes, eb) ||
                !dfm_m4_need_buf(&rargs[2], kv_bytes, eb) ||
                !dfm_m4_need_buf(&rargs[4], q_bytes, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)((1u << 0) | (1u << 1) | (1u << 2));
            out_read_bytes[0] = q_bytes;
            out_read_bytes[1] = kv_bytes;
            out_read_bytes[2] = kv_bytes;
            if ((p.flags & 4u) != 0u) {
                uint64_t mb = ((p.flags & 8u) != 0u) ? p.B : 1u;
                if (!dfm_m4_mul_u64(mb, p.S_kv, &req) || !dfm_m4_need_buf(&rargs[3], req, 1u)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)(1u << 3);
                out_read_bytes[3] = req;
            }
            full_wmask |= (uint16_t)(1u << 4);
            out_write_bytes[4] = q_bytes;
            break;
        }
        case M4_FAM_FLASH_DECODE_GQA: {
            M4FlashDecodeGqaParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (cmd->tg[0] != 128u || cmd->tg[1] != 1u || cmd->tg[2] != 1u ||
                p.B == 0u || p.H_q == 0u || p.H_kv == 0u || (p.H_q % p.H_kv) != 0u ||
                (p.H_q / p.H_kv) > 16u || p.S_q == 0u || p.capacity == 0u ||
                p.capacity > (uint32_t)INT32_MAX || p.sel_len > (uint32_t)INT32_MAX ||
                p.D == 0u || p.D > 256u || p.num_splits == 0u || p.num_splits > 64u ||
                (p.flags & ~0x1FFFu) != 0u || p.pad0 != 0u ||
                (p.scale_bits & 0x7F800000u) == 0x7F800000u) {
                return DFM_M4_E_BOUNDS;
            }
            uint32_t fl = p.flags;
            int has_pos_buf = (fl & (1u << 3)) != 0u;
            int pos_is_s32 = (fl & (1u << 4)) != 0u;
            int sparse = (fl & (1u << 5)) != 0u;
            int has_gate = (fl & (1u << 6)) != 0u;
            int gate_native = (fl & (1u << 7)) != 0u;
            int has_mask = (fl & (1u << 8)) != 0u;
            int mask_batched = (fl & (1u << 9)) != 0u;
            int has_vis_pos = (fl & (1u << 11)) != 0u;
            int tree_mask = (fl & (1u << 12)) != 0u;
            if ((sparse && has_mask) || (sparse && p.sel_len == 0u) || (!sparse && p.sel_len != 0u) ||
                (tree_mask && (sparse || has_mask || p.S_q > 32u || (!has_pos_buf && !has_vis_pos))) ||
                (!has_pos_buf && pos_is_s32) || (!has_gate && gate_native) ||
                (!has_mask && mask_batched)) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t gx_need = 0u, gx_tot = 0u;
            if (!dfm_m4_mul3_u64(p.B, p.H_kv, p.S_q, &gx_need) ||
                !dfm_m4_mul_u64(gx_need, 128u, &gx_tot) || gx_tot > UINT32_MAX ||
                cmd->grid[0] != gx_need || cmd->grid[1] != p.num_splits || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t rows = 0u, q_bytes = 0u, kv_bytes = 0u;
            if (!dfm_m4_mul3_u64(p.B, p.H_q, p.S_q, &rows) ||
                !dfm_m4_mul3_u64(rows, p.D, eb, &q_bytes) ||
                !dfm_m4_mul4_u64(p.B, p.H_kv, p.capacity, p.D, &kv_bytes) ||
                !dfm_m4_mul_u64(kv_bytes, eb, &kv_bytes) ||
                !dfm_m4_need_buf(&rargs[0], q_bytes, eb) ||
                !dfm_m4_need_buf(&rargs[1], kv_bytes, eb) ||
                !dfm_m4_need_buf(&rargs[2], kv_bytes, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)((1u << 0) | (1u << 1) | (1u << 2));
            out_read_bytes[0] = q_bytes;
            out_read_bytes[1] = kv_bytes;
            out_read_bytes[2] = kv_bytes;
            if (has_pos_buf) {
                uint64_t psz = pos_is_s32 ? 4u : 8u;
                if (!dfm_m4_need_buf(&rargs[3], psz, psz)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 3);
                out_read_bytes[3] = psz;
            }
            if (sparse) {
                uint64_t sel_bytes = 0u;
                if (!dfm_m4_mul4_u64(p.B, p.S_q, p.sel_len, 4u, &sel_bytes) ||
                    !dfm_m4_need_buf(&rargs[4], sel_bytes, 4u)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)(1u << 4);
                out_read_bytes[4] = sel_bytes;
            } else if (has_mask) {
                uint64_t mb = mask_batched ? p.B : 1u;
                uint64_t m_bytes = 0u;
                if (!dfm_m4_mul_u64(mb, p.capacity, &m_bytes) ||
                    !dfm_m4_need_buf(&rargs[4], m_bytes, 1u)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)(1u << 4);
                out_read_bytes[4] = m_bytes;
            } else if (tree_mask) {
                uint64_t tm_bytes = 0u;
                if (!dfm_m4_mul_u64(p.S_q, 4u, &tm_bytes) ||
                    !dfm_m4_need_buf(&rargs[4], tm_bytes, 4u)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)(1u << 4);
                out_read_bytes[4] = tm_bytes;
            }
            if (p.num_splits == 1u) {
                if (has_gate) {
                    if (!dfm_m4_need_buf(&rargs[5], q_bytes, eb)) return DFM_M4_E_BOUNDS;
                    rmask |= (uint16_t)(1u << 5);
                    out_read_bytes[5] = q_bytes;
                }
                wmask = (uint16_t)(1u << 8);
                if (!dfm_m4_need_buf(&rargs[8], q_bytes, eb)) return DFM_M4_E_BOUNDS;
                full_wmask |= (uint16_t)(1u << 8);
                out_write_bytes[8] = q_bytes;
            } else {
                wmask = (uint16_t)((1u << 6) | (1u << 7));
                uint64_t po_bytes = 0u, pml_bytes = 0u;
                if (!dfm_m4_mul4_u64(rows, p.num_splits, p.D, 4u, &po_bytes) ||
                    !dfm_m4_mul4_u64(rows, p.num_splits, 2u, 4u, &pml_bytes) ||
                    !dfm_m4_need_buf(&rargs[6], po_bytes, 16u) ||
                    !dfm_m4_need_buf(&rargs[7], pml_bytes, 4u)) {
                    return DFM_M4_E_BOUNDS;
                }
                full_wmask |= (uint16_t)((1u << 6) | (1u << 7));
                out_write_bytes[6] = po_bytes;
                out_write_bytes[7] = pml_bytes;
            }
            break;
        }
        case M4_FAM_FLASH_DECODE_GQA_COMBINE: {
            M4FlashDecodeGqaParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (cmd->tg[0] != 128u || cmd->tg[1] != 1u || cmd->tg[2] != 1u ||
                p.B == 0u || p.H_q == 0u || p.H_kv == 0u || (p.H_q % p.H_kv) != 0u ||
                p.S_q == 0u || p.D == 0u || p.D > 256u ||
                p.num_splits == 0u || p.num_splits > 64u ||
                (p.flags & ~0x1FFFu) != 0u || p.pad0 != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            int has_gate = (p.flags & (1u << 6)) != 0u;
            int gate_native = (p.flags & (1u << 7)) != 0u;
            if (!has_gate && gate_native) return DFM_M4_E_BOUNDS;
            uint64_t rows = 0u, gx_tot = 0u;
            if (!dfm_m4_mul3_u64(p.B, p.H_q, p.S_q, &rows) ||
                !dfm_m4_mul_u64(rows, 128u, &gx_tot) || gx_tot > UINT32_MAX ||
                cmd->grid[0] != rows || cmd->grid[1] != 1u || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t po_bytes = 0u, pml_bytes = 0u, out_bytes = 0u;
            if (!dfm_m4_mul4_u64(rows, p.num_splits, p.D, 4u, &po_bytes) ||
                !dfm_m4_mul4_u64(rows, p.num_splits, 2u, 4u, &pml_bytes) ||
                !dfm_m4_mul3_u64(rows, p.D, eb, &out_bytes) ||
                !dfm_m4_need_buf(&rargs[0], po_bytes, 16u) ||
                !dfm_m4_need_buf(&rargs[1], pml_bytes, 4u) ||
                !dfm_m4_need_buf(&rargs[3], out_bytes, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)((1u << 0) | (1u << 1));
            out_read_bytes[0] = po_bytes;
            out_read_bytes[1] = pml_bytes;
            if (has_gate) {
                if (!dfm_m4_need_buf(&rargs[2], out_bytes, eb)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 2);
                out_read_bytes[2] = out_bytes;
            }
            full_wmask |= (uint16_t)(1u << 3);
            out_write_bytes[3] = out_bytes;
            break;
        }
        case M4_FAM_FLASH_PREFILL_D256: {
            M4FlashPrefillD256Params p;
            memcpy(&p, cmd->params, sizeof(p));
            uint64_t D = 256u;
            if (cmd->tg[0] != 128u || cmd->tg[1] != 1u || cmd->tg[2] != 1u ||
                p.B == 0u || p.H_q == 0u || p.H_kv == 0u || (p.H_q % p.H_kv) != 0u ||
                p.S_q == 0u || p.S_q > (uint32_t)INT32_MAX ||
                p.capacity == 0u || p.capacity > (uint32_t)INT32_MAX ||
                (p.flags & ~0xFFFu) != 0u || p.pad0 != 0u || p.pad1 != 0u || p.pad2 != 0u ||
                (p.scale_bits & 0x7F800000u) == 0x7F800000u) {
                return DFM_M4_E_BOUNDS;
            }
            uint32_t fl = p.flags;
            int q_bshd = (fl & (1u << 0)) != 0u;
            int kv_bshd = (fl & (1u << 1)) != 0u;
            int has_pos_buf = (fl & (1u << 3)) != 0u;
            int pos_is_s32 = (fl & (1u << 4)) != 0u;
            int sparse = (fl & (1u << 5)) != 0u;
            int has_gate = (fl & (1u << 6)) != 0u;
            int gate_native = (fl & (1u << 7)) != 0u;
            int has_mask = (fl & (1u << 8)) != 0u;
            int mask_batched = (fl & (1u << 9)) != 0u;
            if ((sparse && has_mask) || (sparse && p.sel_len == 0u) || (!sparse && p.sel_len != 0u) ||
                (!has_pos_buf && pos_is_s32) || (!has_gate && gate_native) ||
                (!has_mask && mask_batched)) {
                return DFM_M4_E_BOUNDS;
            }
            if (sparse) {
                if ((p.H_q / p.H_kv) > 16u || p.sel_len > (uint32_t)INT32_MAX) return DFM_M4_E_BOUNDS;
                uint64_t bh_kv = 0u, gx_tot = 0u;
                if (!dfm_m4_mul_u64(p.B, p.H_kv, &bh_kv) || bh_kv > UINT32_MAX ||
                    !dfm_m4_mul_u64(p.S_q, 128u, &gx_tot) || gx_tot > UINT32_MAX ||
                    cmd->grid[0] != p.S_q || cmd->grid[1] != bh_kv || cmd->grid[2] != 1u) {
                    return DFM_M4_E_BOUNDS;
                }
            } else {
                uint64_t q_stride = q_bshd ? ((uint64_t)p.H_q * D) : D;
                uint64_t kv_stride = kv_bshd ? ((uint64_t)p.H_kv * D) : D;
                if (q_stride > (uint32_t)INT32_MAX || kv_stride > (uint32_t)INT32_MAX) {
                    return DFM_M4_E_BOUNDS;
                }
                uint64_t bh = 0u, gx_tot = 0u;
                uint64_t gx_need = dfm_m4_ceil_div_u64(p.S_q, 16u);
                if (!dfm_m4_mul_u64(p.B, p.H_q, &bh) || bh > UINT32_MAX ||
                    !dfm_m4_mul_u64(gx_need, 128u, &gx_tot) || gx_tot > UINT32_MAX ||
                    cmd->grid[0] != gx_need || cmd->grid[1] != bh || cmd->grid[2] != 1u) {
                    return DFM_M4_E_BOUNDS;
                }
            }
            uint64_t q_bytes = 0u, kv_bytes = 0u;
            if (!dfm_m4_mul4_u64(p.B, p.H_q, p.S_q, D, &q_bytes) ||
                !dfm_m4_mul_u64(q_bytes, eb, &q_bytes) ||
                !dfm_m4_mul4_u64(p.B, p.H_kv, p.capacity, D, &kv_bytes) ||
                !dfm_m4_mul_u64(kv_bytes, eb, &kv_bytes) ||
                !dfm_m4_need_buf(&rargs[0], q_bytes, eb) ||
                !dfm_m4_need_buf(&rargs[1], kv_bytes, eb) ||
                !dfm_m4_need_buf(&rargs[2], kv_bytes, eb) ||
                !dfm_m4_need_buf(&rargs[6], q_bytes, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)((1u << 0) | (1u << 1) | (1u << 2));
            out_read_bytes[0] = q_bytes;
            out_read_bytes[1] = kv_bytes;
            out_read_bytes[2] = kv_bytes;
            if (has_pos_buf) {
                uint64_t psz = pos_is_s32 ? 4u : 8u;
                if (!dfm_m4_need_buf(&rargs[3], psz, psz)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 3);
                out_read_bytes[3] = psz;
            }
            if (sparse) {
                uint64_t sel_bytes = 0u;
                if (!dfm_m4_mul4_u64(p.B, p.S_q, p.sel_len, 4u, &sel_bytes) ||
                    !dfm_m4_need_buf(&rargs[4], sel_bytes, 4u)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)(1u << 4);
                out_read_bytes[4] = sel_bytes;
            } else if (has_mask) {
                uint64_t mb = mask_batched ? p.B : 1u;
                uint64_t m_bytes = 0u;
                if (!dfm_m4_mul_u64(mb, p.capacity, &m_bytes) ||
                    !dfm_m4_need_buf(&rargs[4], m_bytes, 1u)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)(1u << 4);
                out_read_bytes[4] = m_bytes;
            }
            if (has_gate) {
                if (!dfm_m4_need_buf(&rargs[5], q_bytes, eb)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 5);
                out_read_bytes[5] = q_bytes;
            }
            full_wmask |= (uint16_t)(1u << 6);
            out_write_bytes[6] = q_bytes;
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
