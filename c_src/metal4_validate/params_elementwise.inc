/* Parameter validation for SwiGLU, indexing, slicing, copy, iota, cast, elementwise, and arg-reduce kernels. */
#ifndef DFM_M4_VALIDATE_INCLUDED
#error "Include only from c_src/dfm_metal4_plan_validate.inc"
#endif

static int32_t dfm_m4_validate_params_elementwise(M4ParamValCtx *vc) {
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
        case M4_FAM_SPLIT_SWIGLU: {
            M4SplitSwigluParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (p.rows == 0u || p.dst_last == 0u) return DFM_M4_E_BOUNDS;
            uint64_t g_end = 0, u_end = 0;
            if (!dfm_m4_add_u64(p.gate_off, p.dst_last, &g_end) || g_end > p.src_last ||
                !dfm_m4_add_u64(p.up_off, p.dst_last, &u_end) || u_end > p.src_last) {
                return DFM_M4_E_BOUNDS;
            }
            int vec4 = ((p.flags & 2u) != 0u && eb == 2u);
            if (vec4) {
                if ((p.dst_last & 3u) != 0u || (p.src_last & 3u) != 0u ||
                    (p.gate_off & 3u) != 0u || (p.up_off & 3u) != 0u ||
                    (rargs[0].abs_offset & 7u) != 0u || (rargs[1].abs_offset & 7u) != 0u) {
                    return DFM_M4_E_BOUNDS;
                }
            }
            uint64_t cols_need = vec4 ? (p.dst_last >> 2) : p.dst_last;
            uint64_t gx_need = dfm_m4_ceil_div_u64(cols_need, cmd->tg[0]);
            uint64_t gx_tot = 0;
            if (!dfm_m4_mul_u64(gx_need, cmd->tg[0], &gx_tot) || gx_tot > UINT32_MAX ||
                cmd->grid[0] != gx_need || cmd->grid[1] > p.rows || cmd->grid[1] > 65535u ||
                cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t src_bytes = 0, out_bytes = 0;
            if (!dfm_m4_mul3_u64(p.rows, p.src_last, eb, &src_bytes) ||
                !dfm_m4_mul3_u64(p.rows, p.dst_last, eb, &out_bytes) ||
                !dfm_m4_need_buf(&rargs[0], src_bytes, eb) ||
                !dfm_m4_need_buf(&rargs[1], out_bytes, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)(1u << 0);
            out_read_bytes[0] = src_bytes;
            full_wmask |= (uint16_t)(1u << 1);
            out_write_bytes[1] = out_bytes;
            break;
        }
        case M4_FAM_GATHER_1D: {
            M4Gather1DParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (tg_total != 256u || p.num_indices == 0u || p.row_bytes == 0u ||
                cmd->grid[0] != p.num_indices || cmd->grid[1] != 1u || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t t_bytes = 0, i_bytes = 0, o_bytes = 0;
            uint64_t ieb = p.idx_is_s32 ? 4u : 8u;
            if (!dfm_m4_mul_u64(p.table_rows, p.row_bytes, &t_bytes) ||
                !dfm_m4_mul_u64(p.num_indices, ieb, &i_bytes) ||
                !dfm_m4_mul_u64(p.num_indices, p.row_bytes, &o_bytes) ||
                !dfm_m4_need_buf(&rargs[2], o_bytes, 1u)) {
                return DFM_M4_E_BOUNDS;
            }
            if (p.table_rows > 0u) {
                if (!dfm_m4_need_buf(&rargs[0], t_bytes, 1u) ||
                    !dfm_m4_need_buf(&rargs[1], i_bytes, ieb)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)((1u << 0) | (1u << 1));
                out_read_bytes[0] = t_bytes;
                out_read_bytes[1] = i_bytes;
            }
            full_wmask |= (uint16_t)(1u << 2);
            out_write_bytes[2] = o_bytes;
            break;
        }
        case M4_FAM_COPY_BYTES: {
            M4CopyBytesParams p;
            memcpy(&p, cmd->params, sizeof(p));
            uint64_t gx_tot = 0;
            if (p.nbytes == 0u || cmd->grid[0] > 65535u || cmd->grid[1] != 1u || cmd->grid[2] != 1u ||
                !dfm_m4_mul_u64(cmd->grid[0], cmd->tg[0], &gx_tot) || gx_tot > UINT32_MAX) {
                return DFM_M4_E_BOUNDS;
            }
            if (!dfm_m4_need_buf(&rargs[0], p.nbytes, 1u) ||
                !dfm_m4_need_buf(&rargs[1], p.nbytes, 1u)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)(1u << 0);
            out_read_bytes[0] = p.nbytes;
            full_wmask |= (uint16_t)(1u << 1);
            out_write_bytes[1] = p.nbytes;
            break;
        }
        case M4_FAM_SLICE_ND: {
            M4SliceNdParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (p.ndim == 0u || p.ndim > 6u || p.total_elems == 0u ||
                (p.elem_bytes != 1u && p.elem_bytes != 2u && p.elem_bytes != 4u && p.elem_bytes != 8u)) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t gx_need = dfm_m4_ceil_div_u64(p.total_elems, cmd->tg[0]);
            uint64_t gx_tot = 0;
            if (!dfm_m4_mul_u64(gx_need, cmd->tg[0], &gx_tot) || gx_tot > UINT32_MAX ||
                cmd->grid[0] != gx_need || cmd->grid[1] != 1u || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t prod = 1u, max_idx = 0u;
            for (uint32_t d = 0; d < p.ndim; d++) {
                if (p.out_shape[d] == 0u) return DFM_M4_E_BOUNDS;
                if (!dfm_m4_mul_u64(prod, p.out_shape[d], &prod)) return DFM_M4_E_BOUNDS;
                uint64_t end_c = 0, term = 0;
                if (!dfm_m4_add_u64(p.starts[d], (uint64_t)p.out_shape[d] - 1u, &end_c) ||
                    !dfm_m4_mul_u64(end_c, p.in_strides[d], &term) ||
                    !dfm_m4_add_u64(max_idx, term, &max_idx)) {
                    return DFM_M4_E_BOUNDS;
                }
            }
            if (prod != p.total_elems) return DFM_M4_E_BOUNDS;
            uint64_t out_bytes = 0, src_bytes = 0, src_elems = 0;
            if (!dfm_m4_mul_u64(p.total_elems, p.elem_bytes, &out_bytes) ||
                !dfm_m4_need_buf(&rargs[1], out_bytes, p.elem_bytes) ||
                !dfm_m4_add_u64(max_idx, 1u, &src_elems) ||
                !dfm_m4_mul_u64(src_elems, p.elem_bytes, &src_bytes) ||
                !dfm_m4_need_buf(&rargs[0], src_bytes, p.elem_bytes)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)(1u << 0);
            out_read_bytes[0] = src_bytes;
            full_wmask |= (uint16_t)(1u << 1);
            out_write_bytes[1] = out_bytes;
            break;
        }
        case M4_FAM_PUT_SLICE_ND: {
            M4PutSliceNdParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (p.ndim == 0u || p.ndim > 6u || p.total_elems == 0u ||
                (p.elem_bytes != 1u && p.elem_bytes != 2u && p.elem_bytes != 4u && p.elem_bytes != 8u) ||
                (p.dyn_axis != 0xFFu && p.dyn_axis >= p.ndim)) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t gx_need = dfm_m4_ceil_div_u64(p.total_elems, cmd->tg[0]);
            uint64_t gx_tot = 0;
            if (!dfm_m4_mul_u64(gx_need, cmd->tg[0], &gx_tot) || gx_tot > UINT32_MAX ||
                cmd->grid[0] != gx_need || cmd->grid[1] != 1u || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t prod = 1u, max_idx = 0u;
            uint32_t act_dims[6];
            uint32_t n_act = 0u;
            for (uint32_t d = 0; d < p.ndim; d++) {
                if (p.src_shape[d] == 0u) return DFM_M4_E_BOUNDS;
                if (!dfm_m4_mul_u64(prod, p.src_shape[d], &prod)) return DFM_M4_E_BOUNDS;
                uint64_t st = (d == p.dyn_axis) ? p.dyn_max : p.starts[d];
                uint64_t end_c = 0, term = 0;
                if (!dfm_m4_add_u64(st, (uint64_t)p.src_shape[d] - 1u, &end_c) ||
                    !dfm_m4_mul_u64(end_c, p.dst_strides[d], &term) ||
                    !dfm_m4_add_u64(max_idx, term, &max_idx)) {
                    return DFM_M4_E_BOUNDS;
                }
                if (p.src_shape[d] > 1u) {
                    if (p.dst_strides[d] == 0u) return DFM_M4_E_BOUNDS;
                    act_dims[n_act++] = d;
                }
            }
            if (prod != p.total_elems) return DFM_M4_E_BOUNDS;
            /* Reject any intra-argument write race / self-overlapping output strides. */
            for (uint32_t i = 1u; i < n_act; i++) {
                uint32_t key = act_dims[i];
                uint32_t j = i;
                while (j > 0u && p.dst_strides[act_dims[j - 1u]] > p.dst_strides[key]) {
                    act_dims[j] = act_dims[j - 1u];
                    j--;
                }
                act_dims[j] = key;
            }
            uint64_t covered_span = 0u;
            for (uint32_t i = 0u; i < n_act; i++) {
                uint32_t d = act_dims[i];
                if ((uint64_t)p.dst_strides[d] <= covered_span) {
                    return DFM_M4_E_BOUNDS;
                }
                uint64_t term = 0u;
                if (!dfm_m4_mul_u64((uint64_t)p.src_shape[d] - 1u, p.dst_strides[d], &term) ||
                    !dfm_m4_add_u64(covered_span, term, &covered_span)) {
                    return DFM_M4_E_BOUNDS;
                }
            }
            uint64_t src_bytes = 0, dst_bytes = 0, dst_elems = 0;
            if (!dfm_m4_mul_u64(p.total_elems, p.elem_bytes, &src_bytes) ||
                !dfm_m4_need_buf(&rargs[1], src_bytes, p.elem_bytes) ||
                !dfm_m4_add_u64(max_idx, 1u, &dst_elems) ||
                !dfm_m4_mul_u64(dst_elems, p.elem_bytes, &dst_bytes) ||
                !dfm_m4_need_buf(&rargs[0], dst_bytes, p.elem_bytes)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)(1u << 1);
            out_read_bytes[1] = src_bytes;
            if (p.dyn_axis < p.ndim) {
                uint64_t dsz = p.dyn_is_s32 ? 4u : 8u;
                if (!dfm_m4_need_buf(&rargs[2], dsz, dsz)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 2);
                out_read_bytes[2] = dsz;
            }
            /* PUT_SLICE_ND writes a sub-slice; full output definition comes from preceding COPY_BYTES. */
            break;
        }
        case M4_FAM_IOTA_S64: {
            M4IotaParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (p.total_elems == 0u || p.axis_len == 0u || p.inner_stride == 0u) return DFM_M4_E_BOUNDS;
            uint64_t gx_need = dfm_m4_ceil_div_u64(p.total_elems, cmd->tg[0]);
            uint64_t gx_tot = 0;
            if (!dfm_m4_mul_u64(gx_need, cmd->tg[0], &gx_tot) || gx_tot > UINT32_MAX ||
                cmd->grid[0] != gx_need || cmd->grid[1] != 1u || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            if (!dfm_m4_mul_u64(p.total_elems, 8u, &req) || !dfm_m4_need_buf(&rargs[0], req, 8u)) {
                return DFM_M4_E_BOUNDS;
            }
            full_wmask |= (uint16_t)(1u << 0);
            out_write_bytes[0] = req;
            break;
        }
        case M4_FAM_IOTA_MASK: {
            M4IotaMaskParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (p.total_elems == 0u || p.axis_len == 0u || p.inner_stride == 0u || p.cmp_op > 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t gx_need = dfm_m4_ceil_div_u64(p.total_elems, cmd->tg[0]);
            uint64_t gx_tot = 0;
            if (!dfm_m4_mul_u64(gx_need, cmd->tg[0], &gx_tot) || gx_tot > UINT32_MAX ||
                cmd->grid[0] != gx_need || cmd->grid[1] != 1u || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t psz = p.pos_is_s32 ? 4u : 8u;
            if (!dfm_m4_need_buf(&rargs[0], psz, psz) ||
                !dfm_m4_need_buf(&rargs[1], p.total_elems, 1u)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)(1u << 0);
            out_read_bytes[0] = psz;
            full_wmask |= (uint16_t)(1u << 1);
            out_write_bytes[1] = p.total_elems;
            break;
        }
        case M4_FAM_ELEM_BINARY: {
            M4ElemBinaryParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (p.total_elems == 0u || p.op > 6u || p.a_is_scalar > 1u || p.b_is_scalar > 1u ||
                (p.flags & ~1u) != 0u || p.pad0 != 0u || p.pad1 != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            if ((p.flags & 1u) == 0u && p.scalar_b_bits != 0u) return DFM_M4_E_BOUNDS;
            if (meta->is_inplace && p.a_is_scalar != 0u) return DFM_M4_E_BOUNDS;
            uint64_t gx_need = dfm_m4_ceil_div_u64(p.total_elems, cmd->tg[0]);
            uint64_t gx_tot = 0;
            if (!dfm_m4_mul_u64(gx_need, cmd->tg[0], &gx_tot) || gx_tot > UINT32_MAX ||
                cmd->grid[0] != gx_need || cmd->grid[1] != 1u || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            if (!dfm_m4_mul_u64(p.total_elems, eb, &req) || !dfm_m4_need_buf(&rargs[2], req, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            if (meta->is_inplace) {
                rmask |= (uint16_t)(1u << 2);
                out_read_bytes[2] = req;
            } else {
                uint64_t a_n = p.a_is_scalar ? 1u : (uint64_t)p.total_elems;
                uint64_t a_req = 0;
                if (!dfm_m4_mul_u64(a_n, eb, &a_req) || !dfm_m4_need_buf(&rargs[0], a_req, eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)(1u << 0);
                out_read_bytes[0] = a_req;
            }
            if ((p.flags & 1u) == 0u) {
                uint64_t b_n = p.b_is_scalar ? 1u : (uint64_t)p.total_elems;
                uint64_t b_req = 0;
                if (!dfm_m4_mul_u64(b_n, eb, &b_req) || !dfm_m4_need_buf(&rargs[1], b_req, eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)(1u << 1);
                out_read_bytes[1] = b_req;
            }
            full_wmask |= (uint16_t)(1u << 2);
            out_write_bytes[2] = req;
            break;
        }
        case M4_FAM_ELEM_UNARY: {
            M4ElemUnaryParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (p.total_elems == 0u || p.op > 10u || p.pad1 != 0u) return DFM_M4_E_BOUNDS;
            if (p.op == 10u) {
                int is_f16 = (kid == DFM_M4_K_ELEM_UNARY_F16 ||
                              kid == DFM_M4_K_ELEM_UNARY_F16_INPLACE);
                if (is_f16 ? !dfm_m4_f32_is_pos_normal_f16(p.pad0)
                           : !dfm_m4_f32_is_pos_finite(p.pad0)) {
                    return DFM_M4_E_BOUNDS;
                }
            } else if (p.pad0 != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t gx_need = dfm_m4_ceil_div_u64(p.total_elems, cmd->tg[0]);
            uint64_t gx_tot = 0;
            if (!dfm_m4_mul_u64(gx_need, cmd->tg[0], &gx_tot) || gx_tot > UINT32_MAX ||
                cmd->grid[0] != gx_need || cmd->grid[1] != 1u || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            if (!dfm_m4_mul_u64(p.total_elems, eb, &req) || !dfm_m4_need_buf(&rargs[1], req, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            if (meta->is_inplace) {
                rmask |= (uint16_t)(1u << 1);
                out_read_bytes[1] = req;
            } else {
                if (!dfm_m4_need_buf(&rargs[0], req, eb)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 0);
                out_read_bytes[0] = req;
            }
            full_wmask |= (uint16_t)(1u << 1);
            out_write_bytes[1] = req;
            break;
        }
        case M4_FAM_CAST: {
            M4CastParams p;
            memcpy(&p, cmd->params, sizeof(p));
            uint32_t seb = dfm_m4_cast_eb(p.src_code);
            uint32_t deb = dfm_m4_cast_eb(p.dst_code);
            if (p.total_elems == 0u || seb == 0u || deb == 0u) return DFM_M4_E_BOUNDS;
            uint64_t gx_need = dfm_m4_ceil_div_u64(p.total_elems, cmd->tg[0]);
            uint64_t gx_tot = 0;
            if (!dfm_m4_mul_u64(gx_need, cmd->tg[0], &gx_tot) || gx_tot > UINT32_MAX ||
                cmd->grid[0] != gx_need || cmd->grid[1] != 1u || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t sb = 0, db = 0;
            if (!dfm_m4_mul_u64(p.total_elems, seb, &sb) || !dfm_m4_need_buf(&rargs[0], sb, seb) ||
                !dfm_m4_mul_u64(p.total_elems, deb, &db) || !dfm_m4_need_buf(&rargs[1], db, deb)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)(1u << 0);
            out_read_bytes[0] = sb;
            full_wmask |= (uint16_t)(1u << 1);
            out_write_bytes[1] = db;
            break;
        }
        case M4_FAM_ARG_REDUCE: {
            M4ArgReduceParams p;
            memcpy(&p, cmd->params, sizeof(p));
            uint32_t ieb = dfm_m4_arg_in_eb(p.in_dtype);
            uint32_t oeb = (p.out_dtype == 0u) ? 8u : ((p.out_dtype == 1u) ? 4u : 0u);
            if (tg_total != 256u || p.outer_size == 0u || p.red_size == 0u ||
                ieb == 0u || oeb == 0u ||
                (p.out_dtype == 1u && p.red_size > (uint32_t)INT32_MAX) ||
                cmd->grid[0] != p.outer_size || cmd->grid[1] != 1u || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t ib = 0, ob = 0;
            if (!dfm_m4_mul3_u64(p.outer_size, p.red_size, ieb, &ib) || !dfm_m4_need_buf(&rargs[0], ib, ieb) ||
                !dfm_m4_mul_u64(p.outer_size, oeb, &ob) || !dfm_m4_need_buf(&rargs[1], ob, oeb)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)(1u << 0);
            out_read_bytes[0] = ib;
            full_wmask |= (uint16_t)(1u << 1);
            out_write_bytes[1] = ob;
            break;
        }
        case M4_FAM_ARG_REDUCE_PART: {
            M4ArgReduceParams p;
            memcpy(&p, cmd->params, sizeof(p));
            uint32_t ieb = dfm_m4_arg_in_eb(p.in_dtype);
            if (tg_total != 256u || p.outer_size == 0u || p.red_size == 0u ||
                ieb == 0u || p.out_dtype > 1u ||
                (p.out_dtype == 1u && p.red_size > (uint32_t)INT32_MAX) ||
                p.num_splits == 0u || p.num_splits > 64u ||
                cmd->grid[0] != p.num_splits || cmd->grid[1] != p.outer_size || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t ib = 0, pb = 0;
            if (!dfm_m4_mul3_u64(p.outer_size, p.red_size, ieb, &ib) || !dfm_m4_need_buf(&rargs[0], ib, ieb) ||
                !dfm_m4_mul3_u64(p.outer_size, p.num_splits, 8u, &pb) ||
                !dfm_m4_need_buf(&rargs[1], pb, 8u) || !dfm_m4_need_buf(&rargs[2], pb, 8u)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)(1u << 0);
            out_read_bytes[0] = ib;
            full_wmask |= (uint16_t)((1u << 1) | (1u << 2));
            out_write_bytes[1] = pb;
            out_write_bytes[2] = pb;
            break;
        }
        case M4_FAM_ARG_REDUCE_FINAL: {
            M4ArgReduceParams p;
            memcpy(&p, cmd->params, sizeof(p));
            uint32_t ieb = dfm_m4_arg_in_eb(p.in_dtype);
            uint32_t oeb = (p.out_dtype == 0u) ? 8u : ((p.out_dtype == 1u) ? 4u : 0u);
            if (tg_total != 64u || p.outer_size == 0u || p.red_size == 0u ||
                ieb == 0u || oeb == 0u ||
                (p.out_dtype == 1u && p.red_size > (uint32_t)INT32_MAX) ||
                p.num_splits == 0u || p.num_splits > 64u ||
                cmd->grid[0] != p.outer_size || cmd->grid[1] != 1u || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t pb = 0, ob = 0;
            if (!dfm_m4_mul3_u64(p.outer_size, p.num_splits, 8u, &pb) ||
                !dfm_m4_need_buf(&rargs[0], pb, 8u) || !dfm_m4_need_buf(&rargs[1], pb, 8u) ||
                !dfm_m4_mul_u64(p.outer_size, oeb, &ob) || !dfm_m4_need_buf(&rargs[2], ob, oeb)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)((1u << 0) | (1u << 1));
            out_read_bytes[0] = pb;
            out_read_bytes[1] = pb;
            full_wmask |= (uint16_t)(1u << 2);
            out_write_bytes[2] = ob;
            break;
        }
        default:
            return -1;
    }

    vc->rmask = rmask;
    vc->full_wmask = full_wmask;
    return DFM_M4_OK;
}
