#include "dfm_m4_common.h"

kernel void dfm_m4_gather_1d(
    const device uchar *table [[buffer(0)]],
    const device uchar *indices [[buffer(1)]],
    device uchar *out [[buffer(2)]],
    constant Gather1DParams &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint row_i = tgid.x;
    if (row_i >= p.num_indices) return;
    device uchar *dst = out + ulong(row_i) * p.row_bytes;
    uint rb = p.row_bytes;
    if (p.table_rows == 0u) {
        if ((rb & 3u) == 0u && ((ulong(dst) & 3ul) == 0ul)) {
            device uint *d4 = reinterpret_cast<device uint *>(dst);
            ulong n4 = ulong(rb) >> 2;
            for (ulong i = ulong(tid); i < n4; i += 256ul) d4[i] = 0u;
        } else {
            for (ulong i = ulong(tid); i < ulong(rb); i += 256ul) dst[i] = 0u;
        }
        return;
    }
    long raw_idx = (p.idx_is_s32 != 0u)
        ? long(reinterpret_cast<const device int *>(indices)[row_i])
        : reinterpret_cast<const device long *>(indices)[row_i];
    if (raw_idx < 0) raw_idx = 0;
    if (raw_idx >= long(p.table_rows)) raw_idx = long(p.table_rows) - 1;

    const device uchar *src = table + ulong(raw_idx) * p.row_bytes;

    if ((rb & 3u) == 0u && ((ulong(src) & 3ul) == 0ul) && ((ulong(dst) & 3ul) == 0ul)) {
        const device uint *s4 = reinterpret_cast<const device uint *>(src);
        device uint *d4 = reinterpret_cast<device uint *>(dst);
        ulong n4 = ulong(rb) >> 2;
        for (ulong i = ulong(tid); i < n4; i += 256ul) d4[i] = s4[i];
    } else {
        for (ulong i = ulong(tid); i < ulong(rb); i += 256ul) dst[i] = src[i];
    }
}

kernel void dfm_m4_copy_bytes(
    const device uchar *src [[buffer(0)]],
    device uchar *dst [[buffer(1)]],
    constant CopyBytesParams &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]],
    uint grid_n [[threads_per_grid]]
) {
    ulong n = p.nbytes;
    if ((n & 15ul) == 0ul && ((ulong(src) & 15ul) == 0ul) && ((ulong(dst) & 15ul) == 0ul)) {
        const device uint4 *s16 = reinterpret_cast<const device uint4 *>(src);
        device uint4 *d16 = reinterpret_cast<device uint4 *>(dst);
        ulong n16 = n >> 4;
        for (ulong i = gid; i < n16; i += grid_n) d16[i] = s16[i];
    } else if ((n & 3ul) == 0ul && ((ulong(src) & 3ul) == 0ul) && ((ulong(dst) & 3ul) == 0ul)) {
        const device uint *s4 = reinterpret_cast<const device uint *>(src);
        device uint *d4 = reinterpret_cast<device uint *>(dst);
        ulong n4 = n >> 2;
        for (ulong i = gid; i < n4; i += grid_n) d4[i] = s4[i];
    } else {
        for (ulong i = gid; i < n; i += grid_n) dst[i] = src[i];
    }
}

kernel void dfm_m4_slice_nd(
    const device uchar *src [[buffer(0)]],
    device uchar *out [[buffer(1)]],
    constant SliceNdParams &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.total_elems) return;
    uint rem = gid;
    ulong in_idx = 0ul;
    for (int d = int(p.ndim) - 1; d >= 0; d--) {
        uint dim = p.out_shape[d];
        uint coord = rem % dim;
        rem /= dim;
        in_idx += (ulong(p.starts[d]) + ulong(coord)) * ulong(p.in_strides[d]);
    }
    uint eb = p.elem_bytes;
    if (eb == 2u) {
        reinterpret_cast<device ushort *>(out)[gid] = reinterpret_cast<const device ushort *>(src)[in_idx];
    } else if (eb == 4u) {
        reinterpret_cast<device uint *>(out)[gid] = reinterpret_cast<const device uint *>(src)[in_idx];
    } else if (eb == 8u) {
        reinterpret_cast<device ulong *>(out)[gid] = reinterpret_cast<const device ulong *>(src)[in_idx];
    } else {
        out[gid] = src[in_idx];
    }
}

kernel void dfm_m4_put_slice_nd(
    device uchar *dst [[buffer(0)]],
    const device uchar *src [[buffer(1)]],
    const device uchar *dyn_start [[buffer(2)]],
    constant PutSliceNdParams &p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.total_elems) return;
    uint dyn_val = 0u;
    if (p.dyn_axis < p.ndim) {
        long raw = (p.dyn_is_s32 != 0u)
            ? long(*reinterpret_cast<const device int *>(dyn_start))
            : *reinterpret_cast<const device long *>(dyn_start);
        if (raw < 0) raw = 0;
        if (raw > long(p.dyn_max)) raw = long(p.dyn_max);
        dyn_val = uint(raw);
    }
    uint rem = gid;
    ulong dst_idx = 0ul;
    for (int d = int(p.ndim) - 1; d >= 0; d--) {
        uint dim = p.src_shape[d];
        uint coord = rem % dim;
        rem /= dim;
        uint st = (uint(d) == p.dyn_axis) ? dyn_val : p.starts[d];
        dst_idx += (ulong(st) + ulong(coord)) * ulong(p.dst_strides[d]);
    }
    uint eb = p.elem_bytes;
    if (eb == 2u) {
        reinterpret_cast<device ushort *>(dst)[dst_idx] = reinterpret_cast<const device ushort *>(src)[gid];
    } else if (eb == 4u) {
        reinterpret_cast<device uint *>(dst)[dst_idx] = reinterpret_cast<const device uint *>(src)[gid];
    } else if (eb == 8u) {
        reinterpret_cast<device ulong *>(dst)[dst_idx] = reinterpret_cast<const device ulong *>(src)[gid];
    } else {
        dst[dst_idx] = src[gid];
    }
}

kernel void dfm_m4_iota_s64(
    device long *out [[buffer(0)]],
    constant IotaParams &p [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.total_elems) return;
    uint coord = (gid / p.inner_stride) % p.axis_len;
    out[gid] = long(coord);
}

kernel void dfm_m4_iota_le_mask_u8(
    const device uchar *pos_buf [[buffer(0)]],
    device uchar *out [[buffer(1)]],
    constant IotaMaskParams &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.total_elems) return;
    long coord = long((gid / p.inner_stride) % p.axis_len);
    long pos = (p.pos_is_s32 != 0u)
        ? long(*reinterpret_cast<const device int *>(pos_buf))
        : *reinterpret_cast<const device long *>(pos_buf);
    bool cond = (p.cmp_op == 0u) ? (coord <= pos) : (coord < pos);
    out[gid] = cond ? uchar(1) : uchar(0);
}

static inline bool dfm_arg_better_f32(float rv, long ri, float lv, long li, bool is_min, bool tie_high) {
    bool rnan = isnan(rv);
    bool lnan = isnan(lv);
    if (rnan) {
        return (!lnan) || (ri > li);
    }
    if (lnan) return false;
    bool strict = is_min ? (rv < lv) : (rv > lv);
    bool tie = (rv == lv) && (tie_high ? (ri > li) : (ri < li));
    return strict || tie;
}

static inline bool dfm_arg_better_i64(long rv, long ri, long lv, long li, bool is_min, bool tie_high) {
    bool strict = is_min ? (rv < lv) : (rv > lv);
    bool tie = (rv == lv) && (tie_high ? (ri > li) : (ri < li));
    return strict || tie;
}

kernel void dfm_m4_arg_reduce(
    const device uchar *in [[buffer(0)]],
    device uchar *out [[buffer(1)]],
    constant ArgReduceParams &p [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (row >= p.outer_size) return;
    ulong red_size = ulong(p.red_size);
    bool is_min = (p.is_min != 0u);
    bool tie_high = (p.tie_high != 0u);
    ulong base = ulong(row) * red_size;

    threadgroup long sm_idx[256];

    if (p.in_dtype <= 2u) {
        threadgroup float sm_val[256];
        float best_v = 0.0f;
        long best_i = -1;
        for (ulong r = ulong(tid); r < red_size; r += 256ul) {
            float v = 0.0f;
            if (p.in_dtype == 0u) v = float(reinterpret_cast<const device bfloat *>(in)[base + r]);
            else if (p.in_dtype == 1u) v = float(reinterpret_cast<const device half *>(in)[base + r]);
            else v = reinterpret_cast<const device float *>(in)[base + r];
            if (best_i < 0 || dfm_arg_better_f32(v, long(r), best_v, best_i, is_min, tie_high)) {
                best_v = v;
                best_i = long(r);
            }
        }
        sm_val[tid] = best_v;
        sm_idx[tid] = best_i;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 128u; s > 0u; s >>= 1) {
            if (tid < s) {
                long ri = sm_idx[tid + s];
                if (ri >= 0) {
                    float rv = sm_val[tid + s];
                    long li = sm_idx[tid];
                    if (li < 0 || dfm_arg_better_f32(rv, ri, sm_val[tid], li, is_min, tie_high)) {
                        sm_val[tid] = rv;
                        sm_idx[tid] = ri;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        threadgroup long sm_ival[256];
        long best_v = 0;
        long best_i = -1;
        for (ulong r = ulong(tid); r < red_size; r += 256ul) {
            long v = (p.in_dtype == 3u)
                ? long(reinterpret_cast<const device int *>(in)[base + r])
                : reinterpret_cast<const device long *>(in)[base + r];
            if (best_i < 0 || dfm_arg_better_i64(v, long(r), best_v, best_i, is_min, tie_high)) {
                best_v = v;
                best_i = long(r);
            }
        }
        sm_ival[tid] = best_v;
        sm_idx[tid] = best_i;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 128u; s > 0u; s >>= 1) {
            if (tid < s) {
                long ri = sm_idx[tid + s];
                if (ri >= 0) {
                    long rv = sm_ival[tid + s];
                    long li = sm_idx[tid];
                    if (li < 0 || dfm_arg_better_i64(rv, ri, sm_ival[tid], li, is_min, tie_high)) {
                        sm_ival[tid] = rv;
                        sm_idx[tid] = ri;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (tid == 0u) {
        long ans = (sm_idx[0] >= 0) ? sm_idx[0] : 0;
        if (p.out_dtype == 0u) {
            reinterpret_cast<device long *>(out)[row] = ans;
        } else {
            reinterpret_cast<device int *>(out)[row] = int(ans);
        }
    }
}

/* Parallel two-pass arg_reduce for large vocabularies (num_splits <= 64). */
kernel void dfm_m4_arg_reduce_part(
    const device uchar *in [[buffer(0)]],
    device ulong *part_val [[buffer(1)]],
    device long *part_idx [[buffer(2)]],
    constant ArgReduceParams &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint split_id = tgid.x;
    uint row = tgid.y;
    uint num_splits = p.num_splits;
    if (row >= p.outer_size || split_id >= num_splits) return;

    ulong red_size = ulong(p.red_size);
    ulong ns = ulong(num_splits);
    ulong chunk = (red_size + ns - 1ul) / ns;
    ulong r_start = ulong(split_id) * chunk;
    ulong r_end = min(red_size, r_start + chunk);
    bool is_min = (p.is_min != 0u);
    bool tie_high = (p.tie_high != 0u);
    ulong base = ulong(row) * red_size;
    ulong slot = ulong(row) * ns + ulong(split_id);

    threadgroup long sm_idx[256];

    if (p.in_dtype <= 2u) {
        threadgroup float sm_val[256];
        float best_v = 0.0f;
        long best_i = -1;
        for (ulong r = r_start + ulong(tid); r < r_end; r += 256ul) {
            float v = 0.0f;
            if (p.in_dtype == 0u) v = float(reinterpret_cast<const device bfloat *>(in)[base + r]);
            else if (p.in_dtype == 1u) v = float(reinterpret_cast<const device half *>(in)[base + r]);
            else v = reinterpret_cast<const device float *>(in)[base + r];
            if (best_i < 0 || dfm_arg_better_f32(v, long(r), best_v, best_i, is_min, tie_high)) {
                best_v = v;
                best_i = long(r);
            }
        }
        sm_val[tid] = best_v;
        sm_idx[tid] = best_i;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 128u; s > 0u; s >>= 1) {
            if (tid < s) {
                long ri = sm_idx[tid + s];
                if (ri >= 0) {
                    float rv = sm_val[tid + s];
                    long li = sm_idx[tid];
                    if (li < 0 || dfm_arg_better_f32(rv, ri, sm_val[tid], li, is_min, tie_high)) {
                        sm_val[tid] = rv;
                        sm_idx[tid] = ri;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) {
            part_val[slot] = ulong(as_type<uint>(sm_val[0]));
            part_idx[slot] = sm_idx[0];
        }
    } else {
        threadgroup long sm_ival[256];
        long best_v = 0;
        long best_i = -1;
        for (ulong r = r_start + ulong(tid); r < r_end; r += 256ul) {
            long v = (p.in_dtype == 3u)
                ? long(reinterpret_cast<const device int *>(in)[base + r])
                : reinterpret_cast<const device long *>(in)[base + r];
            if (best_i < 0 || dfm_arg_better_i64(v, long(r), best_v, best_i, is_min, tie_high)) {
                best_v = v;
                best_i = long(r);
            }
        }
        sm_ival[tid] = best_v;
        sm_idx[tid] = best_i;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 128u; s > 0u; s >>= 1) {
            if (tid < s) {
                long ri = sm_idx[tid + s];
                if (ri >= 0) {
                    long rv = sm_ival[tid + s];
                    long li = sm_idx[tid];
                    if (li < 0 || dfm_arg_better_i64(rv, ri, sm_ival[tid], li, is_min, tie_high)) {
                        sm_ival[tid] = rv;
                        sm_idx[tid] = ri;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) {
            part_val[slot] = as_type<ulong>(sm_ival[0]);
            part_idx[slot] = sm_idx[0];
        }
    }
}

kernel void dfm_m4_arg_reduce_final(
    const device ulong *part_val [[buffer(0)]],
    const device long *part_idx [[buffer(1)]],
    device uchar *out [[buffer(2)]],
    constant ArgReduceParams &p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (row >= p.outer_size) return;
    uint num_splits = p.num_splits;
    bool is_min = (p.is_min != 0u);
    bool tie_high = (p.tie_high != 0u);
    ulong base = ulong(row) * num_splits;

    threadgroup long sm_idx[64];
    if (p.in_dtype <= 2u) {
        threadgroup float sm_val[64];
        if (tid < num_splits) {
            sm_val[tid] = as_type<float>(uint(part_val[base + tid]));
            sm_idx[tid] = part_idx[base + tid];
        } else {
            sm_val[tid] = 0.0f;
            sm_idx[tid] = -1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 32u; s > 0u; s >>= 1) {
            if (tid < s) {
                long ri = sm_idx[tid + s];
                if (ri >= 0) {
                    float rv = sm_val[tid + s];
                    long li = sm_idx[tid];
                    if (li < 0 || dfm_arg_better_f32(rv, ri, sm_val[tid], li, is_min, tie_high)) {
                        sm_val[tid] = rv;
                        sm_idx[tid] = ri;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        threadgroup long sm_ival[64];
        if (tid < num_splits) {
            sm_ival[tid] = as_type<long>(part_val[base + tid]);
            sm_idx[tid] = part_idx[base + tid];
        } else {
            sm_ival[tid] = 0;
            sm_idx[tid] = -1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 32u; s > 0u; s >>= 1) {
            if (tid < s) {
                long ri = sm_idx[tid + s];
                if (ri >= 0) {
                    long rv = sm_ival[tid + s];
                    long li = sm_idx[tid];
                    if (li < 0 || dfm_arg_better_i64(rv, ri, sm_ival[tid], li, is_min, tie_high)) {
                        sm_ival[tid] = rv;
                        sm_idx[tid] = ri;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (tid == 0u) {
        long ans = (sm_idx[0] >= 0) ? sm_idx[0] : 0;
        if (p.out_dtype == 0u) {
            reinterpret_cast<device long *>(out)[row] = ans;
        } else {
            reinterpret_cast<device int *>(out)[row] = int(ans);
        }
    }
}

/* =========================================================================
 * Quantized 4-Bit Embedding Row Gather (Single Table & Paired Arenas)
 * ========================================================================= */

static inline ulong dfm_qg_align16(ulong n) {
    return (n + 15ul) & ~15ul;
}

template <typename T>
static void dfm_quant_gather_w4_impl(
    const device uchar *ids,
    device T *out,
    const device uchar *d0,
    const device uchar *d1,
    const device uchar *d2,
    const device uchar *d3,
    const device uchar *d4,
    const device uchar *d5,
    const device uchar *d6,
    const device uchar *d7,
    constant QuantGatherW4Params &p,
    uint2 tgid,
    uint tid,
    uint tpg
) {
    uint tab = tgid.x;
    uint tok = tgid.y;
    if (tab >= p.n_tables || tok >= p.n_tok) return;

    uint dim = p.dim;
    uint k_words = dim >> 3;
    uint num_groups = dim / p.group_size;
    bool arena_mode = (p.flags & 1u) != 0u;
    bool has_bias = (p.flags & 2u) != 0u;
    bool zero_oob = (p.flags & 4u) != 0u;

    device T *out_row = out + (ulong(tok) * ulong(p.n_tables) + ulong(tab)) * ulong(dim);
    bool aligned_out = ((ulong(out_row) & 7ul) == 0ul);
    uint t_rows = p.table_rows[tab];

    if (t_rows == 0u) {
        using Vec4 = vec<T, 4>;
        for (uint wi = tid; wi < k_words; wi += tpg) {
            if (aligned_out) {
                device Vec4 *o4 = reinterpret_cast<device Vec4 *>(out_row + ulong(wi) * 8ul);
                o4[0] = Vec4(T(0.0f));
                o4[1] = Vec4(T(0.0f));
            } else {
                ulong c0 = ulong(wi) * 8ul;
                for (uint j = 0u; j < 8u; j++) out_row[c0 + j] = T(0.0f);
            }
        }
        return;
    }

    ulong id_pos = ulong(tok) * ulong(p.n_tables) + ulong(tab);
    ulong row_idx = 0ul;
    bool is_oob = false;
    if (p.idx_dtype == 0u) {
        int raw = reinterpret_cast<const device int *>(ids)[id_pos];
        if (raw < 0) {
            is_oob = true;
            row_idx = 0ul;
        } else if (ulong(uint(raw)) >= ulong(t_rows)) {
            is_oob = true;
            row_idx = ulong(t_rows - 1u);
        } else {
            row_idx = ulong(uint(raw));
        }
    } else if (p.idx_dtype == 1u) {
        uint raw = reinterpret_cast<const device uint *>(ids)[id_pos];
        if (ulong(raw) >= ulong(t_rows)) {
            is_oob = true;
            row_idx = ulong(t_rows - 1u);
        } else {
            row_idx = ulong(raw);
        }
    } else {
        long raw = reinterpret_cast<const device long *>(ids)[id_pos];
        if (raw < 0) {
            is_oob = true;
            row_idx = 0ul;
        } else if (ulong(raw) >= ulong(t_rows)) {
            is_oob = true;
            row_idx = ulong(t_rows - 1u);
        } else {
            row_idx = ulong(raw);
        }
    }

    if (is_oob && zero_oob) {
        using Vec4 = vec<T, 4>;
        for (uint wi = tid; wi < k_words; wi += tpg) {
            if (aligned_out) {
                device Vec4 *o4 = reinterpret_cast<device Vec4 *>(out_row + ulong(wi) * 8ul);
                o4[0] = Vec4(T(0.0f));
                o4[1] = Vec4(T(0.0f));
            } else {
                ulong c0 = ulong(wi) * 8ul;
                for (uint j = 0u; j < 8u; j++) out_row[c0 + j] = T(0.0f);
            }
        }
        return;
    }

    const device uint *w_base = nullptr;
    const device T *s_base = nullptr;
    const device T *b_base = nullptr;

    if (!arena_mode) {
        w_base = reinterpret_cast<const device uint *>(d0);
        s_base = reinterpret_cast<const device T *>(d1);
        b_base = has_bias ? reinterpret_cast<const device T *>(d2) : s_base;
    } else {
        uint arena_idx = tab >> 1;
        uint slot = tab & 1u;
        const device uchar *arena = d0;
        switch (arena_idx) {
            case 0u: arena = d0; break;
            case 1u: arena = d1; break;
            case 2u: arena = d2; break;
            case 3u: arena = d3; break;
            case 4u: arena = d4; break;
            case 5u: arena = d5; break;
            case 6u: arena = d6; break;
            default: arena = d7; break;
        }
        ulong w_row_bytes = ulong(k_words) * 4ul;
        ulong sb_row_bytes = ulong(num_groups) * ulong(sizeof(T));
        ulong r0 = ulong(p.table_rows[arena_idx * 2u]);
        ulong w0_off = 0ul;
        ulong s0_off = dfm_qg_align16(w0_off + r0 * w_row_bytes);
        ulong b0_off = has_bias ? dfm_qg_align16(s0_off + r0 * sb_row_bytes) : s0_off;
        if (slot == 0u) {
            w_base = reinterpret_cast<const device uint *>(arena + w0_off);
            s_base = reinterpret_cast<const device T *>(arena + s0_off);
            b_base = reinterpret_cast<const device T *>(arena + b0_off);
        } else {
            ulong r1 = ulong(t_rows);
            ulong w1_off = dfm_qg_align16((has_bias ? b0_off : s0_off) + r0 * sb_row_bytes);
            ulong s1_off = dfm_qg_align16(w1_off + r1 * w_row_bytes);
            ulong b1_off = has_bias ? dfm_qg_align16(s1_off + r1 * sb_row_bytes) : s1_off;
            w_base = reinterpret_cast<const device uint *>(arena + w1_off);
            s_base = reinterpret_cast<const device T *>(arena + s1_off);
            b_base = reinterpret_cast<const device T *>(arena + b1_off);
        }
    }

    const device uint *w_row = w_base + row_idx * ulong(k_words);
    const device T *s_row = s_base + row_idx * ulong(num_groups);
    const device T *b_row = b_base + row_idx * ulong(num_groups);
    uint words_per_group = p.group_size >> 3;
    uint wpg_shift = (words_per_group == 4u) ? 2u : ((words_per_group == 8u) ? 3u : 4u);

    using Vec4 = vec<T, 4>;
    for (uint wi = tid; wi < k_words; wi += tpg) {
        uint word = w_row[wi];
        uint g = wi >> wpg_shift;
        float sc = float(s_row[g]);
        float bi = has_bias ? float(b_row[g]) : 0.0f;

        ushort lo = ushort(word);
        ushort hi = ushort(word >> 16);
        float4 v0;
        float4 v1;
        if (has_bias) {
            float4 q0 = float4(lo & 0xFu, (lo >> 4) & 0xFu, (lo >> 8) & 0xFu, lo >> 12);
            float4 q1 = float4(hi & 0xFu, (hi >> 4) & 0xFu, (hi >> 8) & 0xFu, hi >> 12);
            v0 = fma(q0, sc, bi);
            v1 = fma(q1, sc, bi);
        } else {
            float4 q0 = float4(int(lo & 0xFu) - 8, int((lo >> 4) & 0xFu) - 8, int((lo >> 8) & 0xFu) - 8, int(lo >> 12) - 8);
            float4 q1 = float4(int(hi & 0xFu) - 8, int((hi >> 4) & 0xFu) - 8, int((hi >> 8) & 0xFu) - 8, int(hi >> 12) - 8);
            v0 = q0 * sc;
            v1 = q1 * sc;
        }

        if (aligned_out) {
            device Vec4 *o4 = reinterpret_cast<device Vec4 *>(out_row + ulong(wi) * 8ul);
            o4[0] = Vec4(v0);
            o4[1] = Vec4(v1);
        } else {
            ulong c0 = ulong(wi) * 8ul;
            out_row[c0 + 0ul] = T(v0.x);
            out_row[c0 + 1ul] = T(v0.y);
            out_row[c0 + 2ul] = T(v0.z);
            out_row[c0 + 3ul] = T(v0.w);
            out_row[c0 + 4ul] = T(v1.x);
            out_row[c0 + 5ul] = T(v1.y);
            out_row[c0 + 6ul] = T(v1.z);
            out_row[c0 + 7ul] = T(v1.w);
        }
    }
}

#define DEFINE_QUANT_GATHER_W4(SFX, T)                                                    \
kernel void dfm_m4_quant_gather_w4_##SFX(                                                 \
    const device uchar *ids [[buffer(0)]],                                                \
    device T *out [[buffer(1)]],                                                          \
    const device uchar *d0 [[buffer(2)]],                                                 \
    const device uchar *d1 [[buffer(3)]],                                                 \
    const device uchar *d2 [[buffer(4)]],                                                 \
    const device uchar *d3 [[buffer(5)]],                                                 \
    const device uchar *d4 [[buffer(6)]],                                                 \
    const device uchar *d5 [[buffer(7)]],                                                 \
    const device uchar *d6 [[buffer(8)]],                                                 \
    const device uchar *d7 [[buffer(9)]],                                                 \
    constant QuantGatherW4Params &p [[buffer(10)]],                                       \
    uint2 tgid [[threadgroup_position_in_grid]],                                          \
    uint tid [[thread_index_in_threadgroup]],                                             \
    uint2 tpg [[threads_per_threadgroup]]                                                 \
) {                                                                                       \
    dfm_quant_gather_w4_impl<T>(ids, out, d0, d1, d2, d3, d4, d5, d6, d7, p, tgid, tid, tpg.x); \
}

DEFINE_QUANT_GATHER_W4(bf16, bfloat)
DEFINE_QUANT_GATHER_W4(f16,  half)

/* =========================================================================
 * Row-Wise Top-K with Optional Softmax / Sum Normalization (1 <= k <= 32)
 * ========================================================================= */

static inline bool dfm_topk_better_f32(float va, int ia, float vb, int ib) {
    if (ib < 0) return ia >= 0;
    if (ia < 0) return false;
    bool an = isnan(va);
    bool bn = isnan(vb);
    if (an != bn) return an;
    if (an) return ia < ib;
    if (va != vb) return va > vb;
    return ia < ib;
}

static inline void dfm_topk_store_val(device uchar *val_out, ulong pos, float v, uint val_dtype) {
    if (val_dtype == 0u) {
        reinterpret_cast<device bfloat *>(val_out)[pos] = bfloat(v);
    } else if (val_dtype == 1u) {
        reinterpret_cast<device half *>(val_out)[pos] = half(v);
    } else {
        reinterpret_cast<device float *>(val_out)[pos] = v;
    }
}

static inline void dfm_topk_store_idx(device uchar *idx_out, ulong pos, int idx, uint idx_dtype) {
    if (idx_dtype == 0u) {
        reinterpret_cast<device int *>(idx_out)[pos] = idx;
    } else {
        reinterpret_cast<device long *>(idx_out)[pos] = long(idx);
    }
}

template <typename T_IN>
static void dfm_top_k_norm_impl(
    const device T_IN *in,
    device uchar *val_out,
    device uchar *idx_out,
    constant TopKParams &p,
    threadgroup float *sm_sg_val,
    threadgroup int *sm_sg_idx,
    threadgroup float *sm_ov,
    threadgroup int *sm_oi,
    uint tgid_x,
    uint grid_x,
    uint tid,
    uint sid,
    uint lid,
    uint tpg
) {
    uint rows = p.rows;
    uint cols = p.cols;
    uint k_val = p.k;
    uint norm_mode = p.norm_mode;
    uint val_dtype = p.val_dtype;
    uint idx_dtype = p.idx_dtype;

    if (cols <= 256u) {
        /* Warp-parallel path: 1 simdgroup per row, up to 8 elements per lane in registers. */
        ulong nwarps = ulong(tpg >> 5);
        ulong row = ulong(tgid_x) * nwarps + ulong(sid);
        ulong row_stride = ulong(grid_x) * nwarps;

        for (; row < ulong(rows); row += row_stride) {
            const device T_IN *row_in = in + row * ulong(cols);
            float reg[8];
            uint mask = 0u;
            #pragma clang loop unroll(full)
            for (uint s = 0u; s < 8u; s++) {
                uint c = lid + s * 32u;
                if (c < cols) {
                    reg[s] = float(row_in[c]);
                    mask |= (1u << s);
                } else {
                    reg[s] = 0.0f;
                }
            }

            float my_val = 0.0f;
            int my_idx = 0;

            for (uint r = 0u; r < k_val; r++) {
                float bv = 0.0f;
                int bi = -1;
                #pragma clang loop unroll(full)
                for (uint s = 0u; s < 8u; s++) {
                    if ((mask & (1u << s)) != 0u) {
                        int ci = int(lid + s * 32u);
                        if (dfm_topk_better_f32(reg[s], ci, bv, bi)) {
                            bv = reg[s];
                            bi = ci;
                        }
                    }
                }

                float ov = simd_shuffle_down(bv, 16u);
                int oi = simd_shuffle_down(bi, 16u);
                if (dfm_topk_better_f32(ov, oi, bv, bi)) { bv = ov; bi = oi; }

                ov = simd_shuffle_down(bv, 8u);
                oi = simd_shuffle_down(bi, 8u);
                if (dfm_topk_better_f32(ov, oi, bv, bi)) { bv = ov; bi = oi; }

                ov = simd_shuffle_down(bv, 4u);
                oi = simd_shuffle_down(bi, 4u);
                if (dfm_topk_better_f32(ov, oi, bv, bi)) { bv = ov; bi = oi; }

                ov = simd_shuffle_down(bv, 2u);
                oi = simd_shuffle_down(bi, 2u);
                if (dfm_topk_better_f32(ov, oi, bv, bi)) { bv = ov; bi = oi; }

                ov = simd_shuffle_down(bv, 1u);
                oi = simd_shuffle_down(bi, 1u);
                if (dfm_topk_better_f32(ov, oi, bv, bi)) { bv = ov; bi = oi; }

                float win_v = simd_broadcast_first(bv);
                int win_i = simd_broadcast_first(bi);
                if (lid == r) {
                    my_val = win_v;
                    my_idx = win_i;
                }
                int diff = win_i - int(lid);
                if (diff >= 0 && (diff & 31) == 0) {
                    uint slot = uint(diff >> 5);
                    mask &= ~(1u << slot);
                }
            }

            ulong out_base = row * ulong(k_val);
            if (norm_mode == 0u) {
                if (lid < k_val) {
                    dfm_topk_store_val(val_out, out_base + ulong(lid), my_val, val_dtype);
                    dfm_topk_store_idx(idx_out, out_base + ulong(lid), my_idx, idx_dtype);
                }
            } else if (norm_mode == 1u) {
                float row_max = simd_broadcast_first(my_val);
                float ev = (lid < k_val) ? exp(my_val - row_max) : 0.0f;
                float sum_e = simd_sum(ev);
                if (lid < k_val) {
                    dfm_topk_store_val(val_out, out_base + ulong(lid), ev / sum_e, val_dtype);
                    dfm_topk_store_idx(idx_out, out_base + ulong(lid), my_idx, idx_dtype);
                }
            } else {
                float fv = (lid < k_val) ? my_val : 0.0f;
                float sum_v = simd_sum(fv);
                if (lid < k_val) {
                    dfm_topk_store_val(val_out, out_base + ulong(lid), fv / sum_v, val_dtype);
                    dfm_topk_store_idx(idx_out, out_base + ulong(lid), my_idx, idx_dtype);
                }
            }
        }
        return;
    }

    /* Block-parallel path (cols > 256, tg = 256 = 8 simdgroups): 1 barrier per round. */
    for (ulong row = ulong(tgid_x); row < ulong(rows); row += ulong(grid_x)) {
        const device T_IN *row_in = in + row * ulong(cols);
        float prev_v = 0.0f;
        int prev_i = -1;

        for (uint r = 0u; r < k_val; r++) {
            float bv = 0.0f;
            int bi = -1;
            for (ulong c = ulong(tid); c < ulong(cols); c += 256ul) {
                float v = float(row_in[c]);
                int ci = int(c);
                if (r == 0u || dfm_topk_better_f32(prev_v, prev_i, v, ci)) {
                    if (dfm_topk_better_f32(v, ci, bv, bi)) {
                        bv = v;
                        bi = ci;
                    }
                }
            }

            float ov = simd_shuffle_down(bv, 16u);
            int oi = simd_shuffle_down(bi, 16u);
            if (dfm_topk_better_f32(ov, oi, bv, bi)) { bv = ov; bi = oi; }

            ov = simd_shuffle_down(bv, 8u);
            oi = simd_shuffle_down(bi, 8u);
            if (dfm_topk_better_f32(ov, oi, bv, bi)) { bv = ov; bi = oi; }

            ov = simd_shuffle_down(bv, 4u);
            oi = simd_shuffle_down(bi, 4u);
            if (dfm_topk_better_f32(ov, oi, bv, bi)) { bv = ov; bi = oi; }

            ov = simd_shuffle_down(bv, 2u);
            oi = simd_shuffle_down(bi, 2u);
            if (dfm_topk_better_f32(ov, oi, bv, bi)) { bv = ov; bi = oi; }

            ov = simd_shuffle_down(bv, 1u);
            oi = simd_shuffle_down(bi, 1u);
            if (dfm_topk_better_f32(ov, oi, bv, bi)) { bv = ov; bi = oi; }

            if (lid == 0u) {
                sm_sg_val[sid] = bv;
                sm_sg_idx[sid] = bi;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sid == 0u) {
                float gv = (lid < 8u) ? sm_sg_val[lid] : 0.0f;
                int gi = (lid < 8u) ? sm_sg_idx[lid] : -1;

                float gov = simd_shuffle_down(gv, 4u);
                int goi = simd_shuffle_down(gi, 4u);
                if (dfm_topk_better_f32(gov, goi, gv, gi)) { gv = gov; gi = goi; }

                gov = simd_shuffle_down(gv, 2u);
                goi = simd_shuffle_down(gi, 2u);
                if (dfm_topk_better_f32(gov, goi, gv, gi)) { gv = gov; gi = goi; }

                gov = simd_shuffle_down(gv, 1u);
                goi = simd_shuffle_down(gi, 1u);
                if (dfm_topk_better_f32(gov, goi, gv, gi)) { gv = gov; gi = goi; }

                if (lid == 0u) {
                    sm_ov[r] = gv;
                    sm_oi[r] = gi;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            prev_v = sm_ov[r];
            prev_i = sm_oi[r];
        }

        if (sid == 0u) {
            float my_val = (lid < k_val) ? sm_ov[lid] : 0.0f;
            int my_idx = (lid < k_val) ? sm_oi[lid] : 0;
            ulong out_base = row * ulong(k_val);
            if (norm_mode == 0u) {
                if (lid < k_val) {
                    dfm_topk_store_val(val_out, out_base + ulong(lid), my_val, val_dtype);
                    dfm_topk_store_idx(idx_out, out_base + ulong(lid), my_idx, idx_dtype);
                }
            } else if (norm_mode == 1u) {
                float row_max = simd_broadcast_first(my_val);
                float ev = (lid < k_val) ? exp(my_val - row_max) : 0.0f;
                float sum_e = simd_sum(ev);
                if (lid < k_val) {
                    dfm_topk_store_val(val_out, out_base + ulong(lid), ev / sum_e, val_dtype);
                    dfm_topk_store_idx(idx_out, out_base + ulong(lid), my_idx, idx_dtype);
                }
            } else {
                float fv = (lid < k_val) ? my_val : 0.0f;
                float sum_v = simd_sum(fv);
                if (lid < k_val) {
                    dfm_topk_store_val(val_out, out_base + ulong(lid), fv / sum_v, val_dtype);
                    dfm_topk_store_idx(idx_out, out_base + ulong(lid), my_idx, idx_dtype);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define DEFINE_TOP_K_NORM(SFX, T_IN)                                                      \
kernel void dfm_m4_top_k_norm_##SFX(                                                      \
    const device T_IN *in [[buffer(0)]],                                                  \
    device uchar *val_out [[buffer(1)]],                                                  \
    device uchar *idx_out [[buffer(2)]],                                                  \
    constant TopKParams &p [[buffer(3)]],                                                 \
    uint tgid_x [[threadgroup_position_in_grid]],                                         \
    uint grid_x [[threadgroups_per_grid]],                                                \
    uint tid [[thread_index_in_threadgroup]],                                             \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]],                                               \
    uint tpg [[threads_per_threadgroup]]                                                  \
) {                                                                                       \
    threadgroup float sm_sg_val[8];                                                       \
    threadgroup int sm_sg_idx[8];                                                         \
    threadgroup float sm_ov[32];                                                          \
    threadgroup int sm_oi[32];                                                            \
    dfm_top_k_norm_impl<T_IN>(                                                            \
        in, val_out, idx_out, p, sm_sg_val, sm_sg_idx, sm_ov, sm_oi,                      \
        tgid_x, grid_x, tid, sid, lid, tpg                                                \
    );                                                                                    \
}

DEFINE_TOP_K_NORM(f32,  float)
DEFINE_TOP_K_NORM(bf16, bfloat)
DEFINE_TOP_K_NORM(f16,  half)

/* =========================================================================
 * Multi-TG 11-Bit Radix/Histogram Row-Wise Top-K (1 <= k <= 64, large cols)
 * Exact match with dfm_topk_better_f32 (NaN highest, +/-0 canonical, tie -> low idx).
 * ========================================================================= */

static inline float dfm_rtk_load_elem(const device uchar *in, ulong pos, uint dtype) {
    if (dtype == 0u) return float(reinterpret_cast<const device bfloat *>(in)[pos]);
    if (dtype == 1u) return float(reinterpret_cast<const device half *>(in)[pos]);
    return reinterpret_cast<const device float *>(in)[pos];
}

static inline float4 dfm_rtk_load_vec4(const device uchar *in, ulong pos4, uint dtype) {
    if (dtype == 0u) return float4(reinterpret_cast<const device bfloat4 *>(in)[pos4]);
    if (dtype == 1u) return float4(reinterpret_cast<const device half4 *>(in)[pos4]);
    return reinterpret_cast<const device float4 *>(in)[pos4];
}

static inline uint dfm_rtk_ordered_bf16(ushort u) {
    if ((u & 0x7FFFu) > 0x7F80u) return 0xFFFFu;
    if ((u & 0x7FFFu) == 0u) return 0x8000u;
    return ((u & 0x8000u) != 0u) ? uint(ushort(~u)) : uint(u ^ 0x8000u);
}

static inline uint dfm_rtk_ordered_f16(ushort u) {
    if ((u & 0x7FFFu) > 0x7C00u) return 0xFFFFu;
    if ((u & 0x7FFFu) == 0u) return 0x8000u;
    return ((u & 0x8000u) != 0u) ? uint(ushort(~u)) : uint(u ^ 0x8000u);
}

static inline uint dfm_rtk_ordered_f32(float f) {
    if (isnan(f)) return 0xFFFFFFFFu;
    if (f == 0.0f) return 0x80000000u;
    uint u = as_type<uint>(f);
    return ((u & 0x80000000u) != 0u) ? (~u) : (u ^ 0x80000000u);
}

static inline uint dfm_rtk_bucket11_elem(const device uchar *in, ulong pos, uint dtype) {
    if (dtype == 0u) return dfm_rtk_ordered_bf16(reinterpret_cast<const device ushort *>(in)[pos]) >> 5u;
    if (dtype == 1u) return dfm_rtk_ordered_f16(reinterpret_cast<const device ushort *>(in)[pos]) >> 5u;
    return dfm_rtk_ordered_f32(reinterpret_cast<const device float *>(in)[pos]) >> 21u;
}

__attribute__((always_inline)) static inline uint4 dfm_rtk_bucket11_vec4(const device uchar *in, ulong pos4, uint dtype) {
    if (dtype == 0u) {
        ushort4 u = reinterpret_cast<const device ushort4 *>(in)[pos4];
        return uint4(
            dfm_rtk_ordered_bf16(u.x) >> 5u,
            dfm_rtk_ordered_bf16(u.y) >> 5u,
            dfm_rtk_ordered_bf16(u.z) >> 5u,
            dfm_rtk_ordered_bf16(u.w) >> 5u
        );
    } else if (dtype == 1u) {
        ushort4 u = reinterpret_cast<const device ushort4 *>(in)[pos4];
        return uint4(
            dfm_rtk_ordered_f16(u.x) >> 5u,
            dfm_rtk_ordered_f16(u.y) >> 5u,
            dfm_rtk_ordered_f16(u.z) >> 5u,
            dfm_rtk_ordered_f16(u.w) >> 5u
        );
    } else {
        float4 f = reinterpret_cast<const device float4 *>(in)[pos4];
        return uint4(
            dfm_rtk_ordered_f32(f.x) >> 21u,
            dfm_rtk_ordered_f32(f.y) >> 21u,
            dfm_rtk_ordered_f32(f.z) >> 21u,
            dfm_rtk_ordered_f32(f.w) >> 21u
        );
    }
}

static inline uint dfm_rtk_next_pow2_min64(uint v) {
    if (v <= 64u) return 64u;
    if (v <= 128u) return 128u;
    if (v <= 256u) return 256u;
    return 512u;
}

__attribute__((always_inline)) static inline void dfm_rtk_bitonic_desc(
    threadgroup float *vals,
    threadgroup int *idxs,
    uint n,
    uint tid
) {
    for (uint size = 2u; size <= n; size <<= 1) {
        for (uint stride = size >> 1; stride > 0u; stride >>= 1) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint pair = tid; pair < (n >> 1); pair += 256u) {
                uint mask = stride - 1u;
                uint pos = ((pair & ~mask) << 1) | (pair & mask);
                uint partner = pos | stride;
                bool want_desc = ((pos & size) == 0u);
                float va = vals[pos];
                int ia = idxs[pos];
                float vb = vals[partner];
                int ib = idxs[partner];
                bool a_better = dfm_topk_better_f32(va, ia, vb, ib);
                if (want_desc ? !a_better : a_better) {
                    vals[pos] = vb; idxs[pos] = ib;
                    vals[partner] = va; idxs[partner] = ia;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

__attribute__((always_inline)) static inline void dfm_rtk_stream_flush(
    threadgroup float *sm_v,
    threadgroup int *sm_i,
    threadgroup atomic_uint &sm_cnt,
    uint k_val,
    uint k_pad,
    uint tid,
    thread float &th_v,
    thread int &th_i
) {
    uint cur = atomic_load_explicit(&sm_cnt, memory_order_relaxed);
    if (cur <= k_pad && th_i >= 0) return;
    uint sort_n = dfm_rtk_next_pow2_min64(cur);
    for (uint j = cur + tid; j < sort_n; j += 256u) {
        sm_v[j] = 0.0f;
        sm_i[j] = -1;
    }
    dfm_rtk_bitonic_desc(sm_v, sm_i, sort_n, tid);
    th_v = sm_v[k_val - 1u];
    th_i = sm_i[k_val - 1u];
    if (tid == 0u) atomic_store_explicit(&sm_cnt, k_pad, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void dfm_m4_top_k_radix_zero(
    device uint *g_hist [[buffer(0)]],
    device uint *g_cand_cnt [[buffer(1)]],
    constant TopKRadixParams &p [[buffer(2)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    ulong gid = ulong(tgid_x) * 256ul + ulong(tid);
    ulong n_hist = ulong(p.rows) * 2048ul;
    if (gid < n_hist) g_hist[gid] = 0u;
    if (gid < ulong(p.rows)) g_cand_cnt[gid] = 0u;
}

kernel void dfm_m4_top_k_radix_hist(
    const device uchar *in [[buffer(0)]],
    device atomic_uint *g_hist [[buffer(1)]],
    constant TopKRadixParams &p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint split_id = tgid.x;
    uint row = tgid.y;
    uint ns = p.splits;
    if (row >= p.rows || split_id >= ns) return;

    threadgroup atomic_uint sm_hist[2048];
    for (uint b = tid; b < 2048u; b += 256u) {
        atomic_store_explicit(&sm_hist[b], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong cols = ulong(p.cols);
    ulong base = ulong(row) * cols;
    ulong align_mask = (p.in_dtype == 2u) ? 15ul : 7ul;
    bool vec4_ok = ((cols & 3ul) == 0ul) && ((ulong(in) & align_mask) == 0ul);

    if (vec4_ok) {
        ulong chunk4 = ((cols >> 2) + ulong(ns) - 1ul) / ulong(ns);
        ulong start4 = ulong(split_id) * chunk4;
        ulong end4 = min(cols >> 2, start4 + chunk4);
        ulong base4 = base >> 2;
        for (ulong i4 = start4 + ulong(tid); i4 < end4; i4 += 256ul) {
            uint4 bk = dfm_rtk_bucket11_vec4(in, base4 + i4, p.in_dtype);
            atomic_fetch_add_explicit(&sm_hist[bk.x], 1u, memory_order_relaxed);
            atomic_fetch_add_explicit(&sm_hist[bk.y], 1u, memory_order_relaxed);
            atomic_fetch_add_explicit(&sm_hist[bk.z], 1u, memory_order_relaxed);
            atomic_fetch_add_explicit(&sm_hist[bk.w], 1u, memory_order_relaxed);
        }
    } else {
        ulong chunk = (cols + ulong(ns) - 1ul) / ulong(ns);
        ulong r_start = ulong(split_id) * chunk;
        ulong r_end = min(cols, r_start + chunk);
        for (ulong i = r_start + ulong(tid); i < r_end; i += 256ul) {
            uint bk = dfm_rtk_bucket11_elem(in, base + i, p.in_dtype);
            atomic_fetch_add_explicit(&sm_hist[bk], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device atomic_uint *row_hist = g_hist + ulong(row) * 2048ul;
    for (uint b = tid; b < 2048u; b += 256u) {
        uint c = atomic_load_explicit(&sm_hist[b], memory_order_relaxed);
        if (c != 0u) {
            atomic_fetch_add_explicit(&row_hist[b], c, memory_order_relaxed);
        }
    }
}

kernel void dfm_m4_top_k_radix_compact(
    const device uchar *in [[buffer(0)]],
    const device uint *g_hist [[buffer(1)]],
    device float *cand_val [[buffer(2)]],
    device int *cand_idx [[buffer(3)]],
    device atomic_uint *g_cand_cnt [[buffer(4)]],
    constant TopKRadixParams &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sid [[simdgroup_index_in_threadgroup]],
    uint lid [[thread_index_in_simdgroup]]
) {
    uint split_id = tgid.x;
    uint row = tgid.y;
    uint ns = p.splits;
    if (row >= p.rows || split_id >= ns) return;
    uint k_val = p.k;

    threadgroup uint sm_sg[8];
    threadgroup uint sm_win[4];
    const device uint *row_hist = g_hist + ulong(row) * 2048ul;

    uint loc[8];
    uint loc_sum = 0u;
    uint d0 = tid * 8u;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 8u; j++) {
        uint c = row_hist[2047u - (d0 + j)];
        loc[j] = c;
        loc_sum += c;
    }
    uint sg_incl = simd_prefix_inclusive_sum(loc_sum);
    if (lid == 31u) sm_sg[sid] = sg_incl;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_base = 0u;
    for (uint s = 0u; s < sid; s++) sg_base += sm_sg[s];
    uint my_excl = sg_base + sg_incl - loc_sum;

    if (my_excl < k_val && my_excl + loc_sum >= k_val) {
        uint run = my_excl;
        for (uint j = 0u; j < 8u; j++) {
            uint c = loc[j];
            if (run + c >= k_val) {
                sm_win[0] = 2047u - (d0 + j);
                sm_win[1] = run;
                sm_win[2] = c;
                break;
            }
            run += c;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint thresh_b = sm_win[0];
    uint gt_count = sm_win[1];
    uint eq_cnt = sm_win[2];

    ulong cols = ulong(p.cols);
    ulong base = ulong(row) * cols;
    ulong cand_base = ulong(row) * ulong(p.cand_cap);
    uint cand_cap = p.cand_cap;
    ulong align_mask = (p.in_dtype == 2u) ? 15ul : 7ul;
    bool vec4_ok = ((cols & 3ul) == 0ul) && ((ulong(in) & align_mask) == 0ul);

    if (gt_count + eq_cnt <= 512u) {
        if (vec4_ok) {
            ulong chunk4 = ((cols >> 2) + ulong(ns) - 1ul) / ulong(ns);
            ulong start4 = ulong(split_id) * chunk4;
            ulong end4 = min(cols >> 2, start4 + chunk4);
            ulong base4 = base >> 2;
            for (ulong i4 = start4 + ulong(tid); i4 < end4; i4 += 256ul) {
                uint4 bk = dfm_rtk_bucket11_vec4(in, base4 + i4, p.in_dtype);
                uint m0 = (bk.x >= thresh_b) ? 1u : 0u;
                uint m1 = (bk.y >= thresh_b) ? 1u : 0u;
                uint m2 = (bk.z >= thresh_b) ? 1u : 0u;
                uint m3 = (bk.w >= thresh_b) ? 1u : 0u;
                uint cnt = m0 + m1 + m2 + m3;
                uint sg_tot = simd_sum(cnt);
                if (sg_tot > 0u) {
                    uint sg_off = simd_prefix_exclusive_sum(cnt);
                    uint b_off = 0u;
                    if (lid == 0u) b_off = atomic_fetch_add_explicit(&g_cand_cnt[row], sg_tot, memory_order_relaxed);
                    b_off = simd_broadcast_first(b_off) + sg_off;
                    if (cnt > 0u) {
                        float4 fv = dfm_rtk_load_vec4(in, base4 + i4, p.in_dtype);
                        int c0 = int(i4 << 2);
                        if (m0 && b_off < cand_cap) { cand_val[cand_base + b_off] = fv.x; cand_idx[cand_base + b_off] = c0;     b_off++; }
                        if (m1 && b_off < cand_cap) { cand_val[cand_base + b_off] = fv.y; cand_idx[cand_base + b_off] = c0 + 1; b_off++; }
                        if (m2 && b_off < cand_cap) { cand_val[cand_base + b_off] = fv.z; cand_idx[cand_base + b_off] = c0 + 2; b_off++; }
                        if (m3 && b_off < cand_cap) { cand_val[cand_base + b_off] = fv.w; cand_idx[cand_base + b_off] = c0 + 3; }
                    }
                }
            }
        } else {
            ulong chunk = (cols + ulong(ns) - 1ul) / ulong(ns);
            ulong r_start = ulong(split_id) * chunk;
            ulong r_end = min(cols, r_start + chunk);
            for (ulong i = r_start + ulong(tid); i < r_end; i += 256ul) {
                uint bk = dfm_rtk_bucket11_elem(in, base + i, p.in_dtype);
                uint take = (bk >= thresh_b) ? 1u : 0u;
                uint sg_tot = simd_sum(take);
                if (sg_tot > 0u) {
                    uint sg_off = simd_prefix_exclusive_sum(take);
                    uint b_off = 0u;
                    if (lid == 0u) b_off = atomic_fetch_add_explicit(&g_cand_cnt[row], sg_tot, memory_order_relaxed);
                    b_off = simd_broadcast_first(b_off) + sg_off;
                    if (take != 0u && b_off < cand_cap) {
                        cand_val[cand_base + b_off] = dfm_rtk_load_elem(in, base + i, p.in_dtype);
                        cand_idx[cand_base + b_off] = int(i);
                    }
                }
            }
        }
    } else {
        uint k_pad = (k_val <= 8u) ? 8u : ((k_val <= 16u) ? 16u : ((k_val <= 32u) ? 32u : 64u));
        threadgroup float sm_v[512];
        threadgroup int sm_i[512];
        threadgroup atomic_uint sm_cnt;
        if (tid < k_pad) { sm_v[tid] = 0.0f; sm_i[tid] = -1; }
        if (tid == 0u) atomic_store_explicit(&sm_cnt, k_pad, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float th_v = 0.0f;
        int th_i = -1;

        ulong chunk = (cols + ulong(ns) - 1ul) / ulong(ns);
        ulong r_start = ulong(split_id) * chunk;
        ulong r_end = min(cols, r_start + chunk);
        for (ulong tile = r_start; tile < r_end; tile += 256ul) {
            ulong c = tile + ulong(tid);
            bool pass = false;
            float v = 0.0f;
            if (c < r_end) {
                uint bk = dfm_rtk_bucket11_elem(in, base + c, p.in_dtype);
                if (bk >= thresh_b) {
                    v = dfm_rtk_load_elem(in, base + c, p.in_dtype);
                    pass = (th_i < 0) || dfm_topk_better_f32(v, int(c), th_v, th_i);
                }
            }
            uint pu = pass ? 1u : 0u;
            uint sg_tot = simd_sum(pu);
            if (sg_tot > 0u) {
                uint sg_off = simd_prefix_exclusive_sum(pu);
                uint b_off = 0u;
                if (lid == 0u) b_off = atomic_fetch_add_explicit(&sm_cnt, sg_tot, memory_order_relaxed);
                b_off = simd_broadcast_first(b_off) + sg_off;
                if (pass) { sm_v[b_off] = v; sm_i[b_off] = int(c); }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint cur = atomic_load_explicit(&sm_cnt, memory_order_relaxed);
            if (cur >= 256u) {
                dfm_rtk_stream_flush(sm_v, sm_i, sm_cnt, k_val, k_pad, tid, th_v, th_i);
            }
        }
        dfm_rtk_stream_flush(sm_v, sm_i, sm_cnt, k_val, k_pad, tid, th_v, th_i);

        threadgroup uint sm_base;
        if (tid == 0u) {
            uint valid_n = 0u;
            for (uint j = 0u; j < k_val; j++) if (sm_i[j] >= 0) valid_n++;
            sm_base = atomic_fetch_add_explicit(&g_cand_cnt[row], valid_n, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < k_val && sm_i[tid] >= 0) {
            uint dst = sm_base + tid;
            if (dst < cand_cap) {
                cand_val[cand_base + dst] = sm_v[tid];
                cand_idx[cand_base + dst] = sm_i[tid];
            }
        }
    }
}

kernel void dfm_m4_top_k_radix_sort(
    const device float *cand_val [[buffer(0)]],
    const device int *cand_idx [[buffer(1)]],
    const device uint *g_cand_cnt [[buffer(2)]],
    device uchar *val_out [[buffer(3)]],
    device uchar *idx_out [[buffer(4)]],
    constant TopKRadixParams &p [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sid [[simdgroup_index_in_threadgroup]],
    uint lid [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows) return;
    uint k_val = p.k;
    uint k_pad = (k_val <= 8u) ? 8u : ((k_val <= 16u) ? 16u : ((k_val <= 32u) ? 32u : 64u));
    uint cnt = min(g_cand_cnt[row], p.cand_cap);
    ulong cand_base = ulong(row) * ulong(p.cand_cap);

    threadgroup float sm_v[512];
    threadgroup int sm_i[512];
    threadgroup atomic_uint sm_cnt;
    threadgroup float sm_norm[2];

    if (cnt <= 512u) {
        uint sort_n = dfm_rtk_next_pow2_min64(cnt);
        for (uint j = tid; j < sort_n; j += 256u) {
            if (j < cnt) {
                sm_v[j] = cand_val[cand_base + j];
                sm_i[j] = cand_idx[cand_base + j];
            } else {
                sm_v[j] = 0.0f;
                sm_i[j] = -1;
            }
        }
        dfm_rtk_bitonic_desc(sm_v, sm_i, sort_n, tid);
    } else {
        if (tid < k_pad) { sm_v[tid] = 0.0f; sm_i[tid] = -1; }
        if (tid == 0u) atomic_store_explicit(&sm_cnt, k_pad, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float th_v = 0.0f;
        int th_i = -1;
        for (uint tile = 0u; tile < cnt; tile += 256u) {
            uint j = tile + tid;
            bool pass = false;
            float v = 0.0f;
            int idx = -1;
            if (j < cnt) {
                v = cand_val[cand_base + j];
                idx = cand_idx[cand_base + j];
                pass = (idx >= 0) && (th_i < 0 || dfm_topk_better_f32(v, idx, th_v, th_i));
            }
            uint pu = pass ? 1u : 0u;
            uint sg_tot = simd_sum(pu);
            if (sg_tot > 0u) {
                uint sg_off = simd_prefix_exclusive_sum(pu);
                uint b_off = 0u;
                if (lid == 0u) b_off = atomic_fetch_add_explicit(&sm_cnt, sg_tot, memory_order_relaxed);
                b_off = simd_broadcast_first(b_off) + sg_off;
                if (pass) { sm_v[b_off] = v; sm_i[b_off] = idx; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint cur = atomic_load_explicit(&sm_cnt, memory_order_relaxed);
            if (cur >= 256u) {
                dfm_rtk_stream_flush(sm_v, sm_i, sm_cnt, k_val, k_pad, tid, th_v, th_i);
            }
        }
        dfm_rtk_stream_flush(sm_v, sm_i, sm_cnt, k_val, k_pad, tid, th_v, th_i);
    }

    ulong out_base = ulong(row) * ulong(k_val);
    uint norm_mode = p.norm_mode;
    uint val_dtype = p.val_dtype;
    uint idx_dtype = p.idx_dtype;

    if (norm_mode == 0u) {
        if (tid < k_val) {
            dfm_topk_store_val(val_out, out_base + ulong(tid), sm_v[tid], val_dtype);
            dfm_topk_store_idx(idx_out, out_base + ulong(tid), sm_i[tid], idx_dtype);
        }
    } else if (norm_mode == 1u) {
        float row_max = sm_v[0];
        float ev = (tid < k_val) ? exp(sm_v[tid] - row_max) : 0.0f;
        float sg_s = simd_sum(ev);
        if (lid == 0u && sid < 2u) sm_norm[sid] = sg_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sum_e = sm_norm[0] + sm_norm[1];
        if (tid < k_val) {
            dfm_topk_store_val(val_out, out_base + ulong(tid), ev / sum_e, val_dtype);
            dfm_topk_store_idx(idx_out, out_base + ulong(tid), sm_i[tid], idx_dtype);
        }
    } else {
        float fv = (tid < k_val) ? sm_v[tid] : 0.0f;
        float sg_s = simd_sum(fv);
        if (lid == 0u && sid < 2u) sm_norm[sid] = sg_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sum_v = sm_norm[0] + sm_norm[1];
        if (tid < k_val) {
            dfm_topk_store_val(val_out, out_base + ulong(tid), fv / sum_v, val_dtype);
            dfm_topk_store_idx(idx_out, out_base + ulong(tid), sm_i[tid], idx_dtype);
        }
    }
}

/* =========================================================================
 * Fused Zero-Temp Weighted Combine (+ Optional Residual Add)
 * ========================================================================= */

static inline float dfm_wc_load_scalar(const device uchar *ptr, ulong idx, uint dtype) {
    if (dtype == 0u) return float(reinterpret_cast<const device bfloat *>(ptr)[idx]);
    if (dtype == 1u) return float(reinterpret_cast<const device half *>(ptr)[idx]);
    return reinterpret_cast<const device float *>(ptr)[idx];
}

static inline float4 dfm_wc_load_vec4(const device uchar *ptr, ulong idx, uint dtype) {
    if (dtype == 0u) return float4(*reinterpret_cast<const device bfloat4 *>(ptr + idx * 2ul));
    if (dtype == 1u) return float4(*reinterpret_cast<const device half4 *>(ptr + idx * 2ul));
    return *reinterpret_cast<const device float4 *>(ptr + idx * 4ul);
}

static inline float dfm_wc_round_dtype(float v, uint dtype) {
    if (dtype == 0u) return float(bfloat(v));
    if (dtype == 1u) return float(half(v));
    return v;
}

static inline float4 dfm_wc_round_dtype4(float4 v, uint dtype) {
    if (dtype == 0u) return float4(bfloat4(v));
    if (dtype == 1u) return float4(half4(v));
    return v;
}

template <typename T_OUT, bool INPLACE>
static void dfm_weighted_combine_impl(
    const device uchar *x,
    const device uchar *w,
    const device uchar *res,
    device T_OUT *out,
    const device uchar *res_gate,
    constant WeightedCombineParams &p,
    uint2 tgid,
    uint2 grid_sz,
    uint tid
) {
    uint col = (tgid.x * 128u + tid) * 4u;
    uint d_dim = p.d;
    if (col >= d_dim) return;

    uint m_outer = p.m_outer;
    uint k_dim = p.k;
    uint x_dt = p.x_dtype;
    uint w_dt = p.w_dtype;
    uint r_dt = p.res_dtype;
    bool has_res = INPLACE || (p.epilogue == 1u);
    uint rg_fl = p.res_gate_flags;
    uint rg_mode = rg_fl & 3u;
    bool rg_bcast = ((rg_fl >> 2) & 1u) != 0u;
    uint rg_dt = (rg_fl >> 3) & 3u;
    bool rg_round = ((rg_fl >> 5) & 1u) != 0u;
    bool round_acc = ((rg_fl >> 6) & 1u) != 0u;

    ulong x_align_mask = (x_dt == 2u) ? 15ul : 7ul;
    ulong r_align_mask = (r_dt == 2u) ? 15ul : 7ul;
    ulong g_align_mask = (rg_dt == 2u) ? 15ul : 7ul;
    ulong o_align_mask = ulong(sizeof(T_OUT) * 4u) - 1ul;
    bool vec_ok = ((d_dim & 3u) == 0u) && (col + 4u <= d_dim) &&
                  ((ulong(x) & x_align_mask) == 0ul) &&
                  ((ulong(out) & o_align_mask) == 0ul) &&
                  (!has_res || INPLACE || ((ulong(res) & r_align_mask) == 0ul)) &&
                  (rg_mode == 0u || rg_bcast || ((ulong(res_gate) & g_align_mask) == 0ul));

    using OutVec4 = vec<T_OUT, 4>;

    for (ulong m = ulong(tgid.y); m < ulong(m_outer); m += ulong(grid_sz.y)) {
        ulong w_base = m * ulong(k_dim);
        ulong x_base = w_base * ulong(d_dim) + ulong(col);
        ulong o_off = m * ulong(d_dim) + ulong(col);

        float gb_scalar = 1.0f;
        if (rg_mode != 0u && rg_bcast) {
            gb_scalar = dfm_wc_load_scalar(res_gate, m, rg_dt);
            if (rg_mode == 2u) {
                gb_scalar = 1.0f / (1.0f + exp(-gb_scalar));
                if (rg_round) gb_scalar = dfm_wc_round_dtype(gb_scalar, rg_dt);
            }
        }

        if (vec_ok) {
            float4 acc = float4(0.0f);
            for (uint ki = 0u; ki < k_dim; ki++) {
                float wv = dfm_wc_load_scalar(w, w_base + ulong(ki), w_dt);
                float4 xv = dfm_wc_load_vec4(x, x_base + ulong(ki) * ulong(d_dim), x_dt);
                acc = fma(xv, wv, acc);
            }
            if (has_res) {
                float4 rv = INPLACE
                    ? float4(*reinterpret_cast<const device OutVec4 *>(out + o_off))
                    : dfm_wc_load_vec4(res, o_off, r_dt);
                if (rg_mode != 0u) {
                    float4 gv = rg_bcast ? float4(gb_scalar) : dfm_wc_load_vec4(res_gate, o_off, rg_dt);
                    if (!rg_bcast && rg_mode == 2u) {
                        gv = float4(1.0f) / (float4(1.0f) + exp(-gv));
                        if (rg_round) gv = dfm_wc_round_dtype4(gv, rg_dt);
                    }
                    rv = rv * gv;
                    if (rg_round) rv = dfm_wc_round_dtype4(rv, r_dt);
                }
                if (round_acc) acc = float4(OutVec4(acc));
                acc += rv;
            }
            *reinterpret_cast<device OutVec4 *>(out + o_off) = OutVec4(acc);
        } else {
            for (uint j = 0u; j < 4u; j++) {
                uint c = col + j;
                if (c < d_dim) {
                    float acc = 0.0f;
                    for (uint ki = 0u; ki < k_dim; ki++) {
                        float wv = dfm_wc_load_scalar(w, w_base + ulong(ki), w_dt);
                        float xv = dfm_wc_load_scalar(x, x_base + ulong(ki) * ulong(d_dim) + ulong(j), x_dt);
                        acc = fma(xv, wv, acc);
                    }
                    if (has_res) {
                        float rv = INPLACE
                            ? float(out[o_off + ulong(j)])
                            : dfm_wc_load_scalar(res, o_off + ulong(j), r_dt);
                        if (rg_mode != 0u) {
                            float gv = rg_bcast ? gb_scalar : dfm_wc_load_scalar(res_gate, o_off + ulong(j), rg_dt);
                            if (!rg_bcast && rg_mode == 2u) {
                                gv = 1.0f / (1.0f + exp(-gv));
                                if (rg_round) gv = dfm_wc_round_dtype(gv, rg_dt);
                            }
                            rv = rv * gv;
                            if (rg_round) rv = dfm_wc_round_dtype(rv, r_dt);
                        }
                        if (round_acc) acc = float(T_OUT(acc));
                        acc += rv;
                    }
                    out[o_off + ulong(j)] = T_OUT(acc);
                }
            }
        }
    }
}

#define DEFINE_WEIGHTED_COMBINE_PAIR(SFX, T_OUT)                                          \
kernel void dfm_m4_weighted_combine_##SFX(                                                \
    const device uchar *x [[buffer(0)]],                                                  \
    const device uchar *w [[buffer(1)]],                                                  \
    const device uchar *res [[buffer(2)]],                                                \
    device T_OUT *out [[buffer(3)]],                                                      \
    const device uchar *res_gate [[buffer(4)]],                                           \
    constant WeightedCombineParams &p [[buffer(5)]],                                      \
    uint2 tgid [[threadgroup_position_in_grid]],                                          \
    uint2 grid_sz [[threadgroups_per_grid]],                                              \
    uint tid [[thread_index_in_threadgroup]]                                              \
) {                                                                                       \
    dfm_weighted_combine_impl<T_OUT, false>(x, w, res, out, res_gate, p, tgid, grid_sz, tid); \
}                                                                                         \
kernel void dfm_m4_weighted_combine_##SFX##_inplace(                                      \
    const device uchar *x [[buffer(0)]],                                                  \
    const device uchar *w [[buffer(1)]],                                                  \
    const device uchar *res [[buffer(2)]],                                                \
    device T_OUT *out [[buffer(3)]],                                                      \
    const device uchar *res_gate [[buffer(4)]],                                           \
    constant WeightedCombineParams &p [[buffer(5)]],                                      \
    uint2 tgid [[threadgroup_position_in_grid]],                                          \
    uint2 grid_sz [[threadgroups_per_grid]],                                              \
    uint tid [[thread_index_in_threadgroup]]                                              \
) {                                                                                       \
    dfm_weighted_combine_impl<T_OUT, true>(x, w, res, out, res_gate, p, tgid, grid_sz, tid); \
}

DEFINE_WEIGHTED_COMBINE_PAIR(bf16, bfloat)
DEFINE_WEIGHTED_COMBINE_PAIR(f16,  half)
DEFINE_WEIGHTED_COMBINE_PAIR(f32,  float)

/* =========================================================================
 * Compressed-Key Rolling Cache Append (Mean Pool + RMSNorm + Partial RoPE)
 * ========================================================================= */

template <typename T>
static void dfm_key_compress_append_impl(
    const device T *raw_k,
    const device T *k_gam,
    const device uchar *pos_buf,
    device T *raw_cache,
    device T *block_cache,
    constant KeyCompressAppendParams &p,
    threadgroup float *sm_rot,
    uint tgid_x,
    uint lid
) {
    ulong row = ulong(tgid_x);
    ulong bt_tot = ulong(p.B) * ulong(p.T);
    if (row >= bt_tot) return;

    uint b = uint(row / ulong(p.T));
    uint t = uint(row % ulong(p.T));
    uint D = p.D;
    uint r = p.compress_ratio;
    uint C = p.capacity;
    uint fl = p.flags;
    bool has_norm = (fl & (1u << 0)) != 0u;
    bool has_gam = (fl & (1u << 1)) != 0u;
    bool cbg = (fl & (1u << 2)) != 0u;
    bool has_pos_buf = (fl & (1u << 3)) != 0u;
    bool pos_is_s32 = (fl & (1u << 4)) != 0u;
    bool round_shift = (fl & (1u << 5)) != 0u;
    bool traditional = (fl & (1u << 6)) != 0u;
    bool pos_tree_depths = (fl & (1u << 7)) != 0u;

    long base_pos = has_pos_buf
        ? (pos_is_s32 ? long(*reinterpret_cast<const device int *>(pos_buf))
                      : *reinterpret_cast<const device long *>(pos_buf))
        : long(p.pos_static);

    uint abs_t_u = 0u;
    if (!dfm_pos_in_cap(base_pos, ulong(t), C, abs_t_u)) return;
    long abs_t = long(abs_t_u);

    ulong tok_stride = (p.raw_tok_stride == 0u) ? ulong(D) : ulong(p.raw_tok_stride);
    ulong raw_b_base = ulong(b) * ulong(p.T) * tok_stride + ulong(p.raw_off);
    ulong raw_cur_base = raw_b_base + ulong(t) * tok_stride;
    ulong cache_b_base = ulong(b) * ulong(C) * ulong(D);
    ulong dst_base = cache_b_base + ulong(abs_t) * ulong(D);

    float r_f = float(r);
    float eps = as_type<float>(p.eps_bits);
    float g_shift = as_type<float>(p.gamma_shift_bits);
    float log2_theta = as_type<float>(p.log2_theta_bits);
    float rope_scale = as_type<float>(p.rope_scale_bits);
    float rope_pos;
    if (pos_tree_depths) {
        ulong depth_u = dfm_read_tree_depth(pos_buf, ulong(t), pos_is_s32);
        long r_sub = long(r - 1u);
        float pos_f;
        if (base_pos >= 0L) {
            pos_f = (depth_u >= ulong(r - 1u))
                ? float(ulong(base_pos) + (depth_u - ulong(r - 1u)))
                : float(base_pos + long(depth_u) - r_sub);
        } else {
            pos_f = float((base_pos - r_sub) + long(depth_u));
        }
        rope_pos = pos_f * rope_scale;
    } else {
        rope_pos = float(abs_t - long(r - 1u)) * rope_scale;
    }
    uint rotary_dim = p.rotary_dim;
    uint half_rot = rotary_dim >> 1;

    /* Fast zero-SMEM, zero-alloca register path for D <= 256, split-half RoPE with half_rot % 32 == 0. */
    if (D <= 256u && !traditional && (rotary_dim == 0u || (half_rot & 31u) == 0u)) {
        float4 r0 = float4(0.0f);
        float4 r1 = float4(0.0f);
        float sq = 0.0f;
        #define DFM_KCA_POOL(OFF, FIELD) do {                                             \
            uint c_ = lid + (OFF);                                                        \
            if (c_ < D) {                                                                 \
                T cur_v_ = raw_k[raw_cur_base + ulong(c_)];                               \
                raw_cache[dst_base + ulong(c_)] = cur_v_;                                 \
                float acc_ = 0.0f;                                                        \
                for (uint j_ = 0u; j_ < r; j_++) {                                        \
                    long src_t_ = abs_t - long(r - 1u) + long(j_);                        \
                    if (src_t_ >= 0L && src_t_ >= base_pos && src_t_ < base_pos + long(p.T)) { \
                        acc_ += float(raw_k[raw_b_base + ulong(src_t_ - base_pos) * tok_stride + ulong(c_)]); \
                    } else if (src_t_ >= 0L && ulong(src_t_) < ulong(C)) {                \
                        acc_ += float(raw_cache[cache_b_base + ulong(src_t_) * ulong(D) + ulong(c_)]); \
                    }                                                                     \
                }                                                                         \
                float pooled_ = float(T(acc_ / r_f));                                     \
                (FIELD) = pooled_;                                                        \
                if (has_norm) sq = fma(pooled_, pooled_, sq);                             \
            }                                                                             \
        } while (0)
        DFM_KCA_POOL(0u, r0.x);   DFM_KCA_POOL(32u, r0.y);
        DFM_KCA_POOL(64u, r0.z);  DFM_KCA_POOL(96u, r0.w);
        if (D > 128u) {
            DFM_KCA_POOL(128u, r1.x); DFM_KCA_POOL(160u, r1.y);
            DFM_KCA_POOL(192u, r1.z); DFM_KCA_POOL(224u, r1.w);
        }
        #undef DFM_KCA_POOL

        if (has_norm) {
            float inv_rms = rsqrt(simd_sum(sq) * (1.0f / float(D)) + eps);
            #define DFM_KCA_NORM(OFF, FIELD) do {                                         \
                uint c_ = lid + (OFF);                                                    \
                if (c_ < D) {                                                             \
                    float nv_ = (FIELD) * inv_rms;                                        \
                    if (has_gam) {                                                        \
                        if (cbg) nv_ = float(T(nv_));                                     \
                        float g_ = float(k_gam[c_]);                                      \
                        if (g_shift != 0.0f) {                                            \
                            g_ += g_shift;                                                \
                            if (round_shift) g_ = float(T(g_));                           \
                        }                                                                 \
                        nv_ *= g_;                                                        \
                    }                                                                     \
                    (FIELD) = float(T(nv_));                                              \
                }                                                                         \
            } while (0)
            DFM_KCA_NORM(0u, r0.x);   DFM_KCA_NORM(32u, r0.y);
            DFM_KCA_NORM(64u, r0.z);  DFM_KCA_NORM(96u, r0.w);
            if (D > 128u) {
                DFM_KCA_NORM(128u, r1.x); DFM_KCA_NORM(160u, r1.y);
                DFM_KCA_NORM(192u, r1.z); DFM_KCA_NORM(224u, r1.w);
            }
            #undef DFM_KCA_NORM
        }

        uint rot_blocks = half_rot >> 5;
        #define DFM_KCA_ROT(RB_IDX, A, B) do {                                            \
            float co_ = 1.0f, si_ = 0.0f;                                                 \
            dfm_rope_sincos(rope_pos, (RB_IDX) * 32u + lid, rotary_dim, log2_theta, co_, si_); \
            float x1_ = (A), x2_ = (B);                                                   \
            (A) = float(T(x1_ * co_ - x2_ * si_));                                        \
            (B) = float(T(x2_ * co_ + x1_ * si_));                                        \
        } while (0)
        if (rot_blocks == 1u) {
            DFM_KCA_ROT(0u, r0.x, r0.y);
        } else if (rot_blocks == 2u) {
            DFM_KCA_ROT(0u, r0.x, r0.z);
            DFM_KCA_ROT(1u, r0.y, r0.w);
        } else if (rot_blocks == 3u) {
            DFM_KCA_ROT(0u, r0.x, r0.w);
            DFM_KCA_ROT(1u, r0.y, r1.x);
            DFM_KCA_ROT(2u, r0.z, r1.y);
        } else if (rot_blocks == 4u) {
            DFM_KCA_ROT(0u, r0.x, r1.x);
            DFM_KCA_ROT(1u, r0.y, r1.y);
            DFM_KCA_ROT(2u, r0.z, r1.z);
            DFM_KCA_ROT(3u, r0.w, r1.w);
        }
        #undef DFM_KCA_ROT

        if (lid + 0u   < D) block_cache[dst_base + ulong(lid + 0u)]   = T(r0.x);
        if (lid + 32u  < D) block_cache[dst_base + ulong(lid + 32u)]  = T(r0.y);
        if (lid + 64u  < D) block_cache[dst_base + ulong(lid + 64u)]  = T(r0.z);
        if (lid + 96u  < D) block_cache[dst_base + ulong(lid + 96u)]  = T(r0.w);
        if (D > 128u) {
            if (lid + 128u < D) block_cache[dst_base + ulong(lid + 128u)] = T(r1.x);
            if (lid + 160u < D) block_cache[dst_base + ulong(lid + 160u)] = T(r1.y);
            if (lid + 192u < D) block_cache[dst_base + ulong(lid + 192u)] = T(r1.z);
            if (lid + 224u < D) block_cache[dst_base + ulong(lid + 224u)] = T(r1.w);
        }
        return;
    }

    /* General path: arbitrary D <= 512, arbitrary even rotary_dim <= D, split-half or traditional. */
    float sq = 0.0f;
    for (uint c = lid; c < D; c += 32u) {
        T cur_v = raw_k[raw_cur_base + ulong(c)];
        raw_cache[dst_base + ulong(c)] = cur_v;
        float acc = 0.0f;
        for (uint j = 0u; j < r; j++) {
            long src_t = abs_t - long(r - 1u) + long(j);
            if (src_t >= 0L && src_t >= base_pos && src_t < base_pos + long(p.T)) {
                acc += float(raw_k[raw_b_base + ulong(src_t - base_pos) * tok_stride + ulong(c)]);
            } else if (src_t >= 0L && ulong(src_t) < ulong(C)) {
                acc += float(raw_cache[cache_b_base + ulong(src_t) * ulong(D) + ulong(c)]);
            }
        }
        float pooled = float(T(acc / r_f));
        sm_rot[c] = pooled;
        if (has_norm) sq = fma(pooled, pooled, sq);
    }

    float inv_rms = has_norm ? rsqrt(simd_sum(sq) * (1.0f / float(D)) + eps) : 1.0f;
    for (uint c = lid; c < D; c += 32u) {
        float v = sm_rot[c];
        if (has_norm) {
            float nv = v * inv_rms;
            if (has_gam) {
                if (cbg) nv = float(T(nv));
                float g = float(k_gam[c]);
                if (g_shift != 0.0f) {
                    g += g_shift;
                    if (round_shift) g = float(T(g));
                }
                nv *= g;
            }
            v = float(T(nv));
        }
        if (c < rotary_dim) {
            sm_rot[c] = v;
        } else {
            block_cache[dst_base + ulong(c)] = T(v);
        }
    }

    if (half_rot > 0u) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = lid; i < half_rot; i += 32u) {
            uint idx1 = traditional ? (i * 2u) : i;
            uint idx2 = traditional ? (i * 2u + 1u) : (i + half_rot);
            float x1 = sm_rot[idx1];
            float x2 = sm_rot[idx2];
            float co = 1.0f;
            float si = 0.0f;
            dfm_rope_sincos(rope_pos, i, rotary_dim, log2_theta, co, si);
            block_cache[dst_base + ulong(idx1)] = T(x1 * co - x2 * si);
            block_cache[dst_base + ulong(idx2)] = T(x2 * co + x1 * si);
        }
    }
}

#define DEFINE_KEY_COMPRESS_APPEND(SFX, T)                                                \
kernel void dfm_m4_key_compress_append_##SFX(                                             \
    const device T *raw_k [[buffer(0)]],                                                  \
    const device T *k_gam [[buffer(1)]],                                                  \
    const device uchar *pos_buf [[buffer(2)]],                                            \
    device T *raw_cache [[buffer(3)]],                                                    \
    device T *block_cache [[buffer(4)]],                                                  \
    constant KeyCompressAppendParams &p [[buffer(5)]],                                    \
    uint tgid_x [[threadgroup_position_in_grid]],                                         \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    threadgroup float sm_rot[512];                                                        \
    dfm_key_compress_append_impl<T>(                                                      \
        raw_k, k_gam, pos_buf, raw_cache, block_cache, p, sm_rot, tgid_x, lid             \
    );                                                                                    \
}

DEFINE_KEY_COMPRESS_APPEND(bf16, bfloat)
DEFINE_KEY_COMPRESS_APPEND(f16,  half)
DEFINE_KEY_COMPRESS_APPEND(f32,  float)

/* =========================================================================
 * Block-Sparse ReLU Indexer Scoring (Q Norm + Partial RoPE + Block ReLU Dot)
 * ========================================================================= */

template <typename T>
static void dfm_block_score_relu_impl(
    const device T *q_raw,
    const device T *q_gam,
    const device T *block_cache,
    const device uchar *pos_buf,
    device float *scores_out,
    constant BlockScoreReluParams &p,
    threadgroup float *sm_q,
    uint2 tgid,
    uint sid,
    uint lid
) {
    ulong row = ulong(tgid.y);
    ulong bt_tot = ulong(p.B) * ulong(p.T);
    if (row >= bt_tot) return;

    uint blk0 = tgid.x * 32u;
    if (blk0 >= p.max_blocks) return;

    uint b = uint(row / ulong(p.T));
    uint t = uint(row % ulong(p.T));
    uint H_idx = p.H_idx;
    uint D = p.D_idx;
    uint r = p.compress_ratio;
    uint C = p.capacity;
    uint fl = p.flags;
    bool has_norm = (fl & (1u << 0)) != 0u;
    bool has_gam = (fl & (1u << 1)) != 0u;
    bool cbg = (fl & (1u << 2)) != 0u;
    bool has_pos_buf = (fl & (1u << 3)) != 0u;
    bool pos_is_s32 = (fl & (1u << 4)) != 0u;
    bool round_shift = (fl & (1u << 5)) != 0u;
    bool traditional = (fl & (1u << 6)) != 0u;

    long base_pos = has_pos_buf
        ? (pos_is_s32 ? long(*reinterpret_cast<const device int *>(pos_buf))
                      : *reinterpret_cast<const device long *>(pos_buf))
        : long(p.pos_static);

    uint vis = dfm_clamp_pos_add(base_pos, ulong(t) + 1ul, C);
    uint n_complete = vis / r;
    ulong sel_len64 = ulong(p.block_topk + 1u) * ulong(r);

    /* Zero-eviction fast path (when budget > 0): fill scores_out with -INFINITY so full_wmask
     * stays exact while skipping Q norm/RoPE and block dot-products. */
    if (p.budget > 0u &&
        (n_complete <= p.block_topk || (vis <= p.budget && ulong(vis) <= sel_len64))) {
        ulong out_row_base = row * ulong(p.max_blocks);
        if (lid == 0u) {
            for (uint jj = 0u; jj < 8u; jj++) {
                uint blk = blk0 + sid * 8u + jj;
                if (blk < p.max_blocks) {
                    scores_out[out_row_base + ulong(blk)] = -INFINITY;
                }
            }
        }
        return;
    }

    float eps = as_type<float>(p.eps_bits);
    float g_shift = as_type<float>(p.gamma_shift_bits);
    float log2_theta = as_type<float>(p.log2_theta_bits);
    float rope_scale = as_type<float>(p.rope_scale_bits);
    float rope_pos = ((base_pos >= 0L)
        ? float(ulong(base_pos) + ulong(t))
        : float(base_pos + long(t))) * rope_scale;
    uint rotary_dim = p.rotary_dim;
    uint half_rot = rotary_dim >> 1;

    ulong q_ts = (p.q_tok_stride == 0u) ? (ulong(H_idx) * ulong(D)) : ulong(p.q_tok_stride);
    ulong q_tok_base = row * q_ts + ulong(p.q_off);

    /* Preprocess all H_idx query heads once into sm_q[H_idx, 256] (16 KB <= 32 KB). */
    for (uint h = sid; h < H_idx; h += 4u) {
        ulong h_base = q_tok_base + ulong(h) * ulong(D);
        threadgroup float *qh = sm_q + h * 256u;

        float sq = 0.0f;
        for (uint c = lid; c < D; c += 32u) {
            float v = float(q_raw[h_base + ulong(c)]);
            qh[c] = v;
            if (has_norm) sq = fma(v, v, sq);
        }
        if (has_norm) {
            float inv_rms = rsqrt(simd_sum(sq) * (1.0f / float(D)) + eps);
            for (uint c = lid; c < D; c += 32u) {
                float nv = qh[c] * inv_rms;
                if (has_gam) {
                    if (cbg) nv = float(T(nv));
                    float g = float(q_gam[c]);
                    if (g_shift != 0.0f) {
                        g += g_shift;
                        if (round_shift) g = float(T(g));
                    }
                    nv *= g;
                }
                qh[c] = float(T(nv));
            }
        }
        if (half_rot > 0u) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = lid; i < half_rot; i += 32u) {
                uint idx1 = traditional ? (i * 2u) : i;
                uint idx2 = traditional ? (i * 2u + 1u) : (i + half_rot);
                float x1 = qh[idx1];
                float x2 = qh[idx2];
                float co = 1.0f;
                float si = 0.0f;
                dfm_rope_sincos(rope_pos, i, rotary_dim, log2_theta, co, si);
                qh[idx1] = float(T(x1 * co - x2 * si));
                qh[idx2] = float(T(x2 * co + x1 * si));
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong bc_b_base = ulong(b) * ulong(C) * ulong(D);
    ulong out_row_base = row * ulong(p.max_blocks);
    float inv_sqrt_d = rsqrt(float(D));
    constexpr ulong k_vec4_mask = ulong(alignof(vec<T, 4>)) - 1ul;
    bool fast_vec4 = ((D == 128u || D == 256u) && ((ulong(block_cache + bc_b_base) & k_vec4_mask) == 0ul));
    uint d_iters = (D + 31u) >> 5;

    for (uint jj = 0u; jj < 8u; jj++) {
        uint blk = blk0 + sid * 8u + jj;
        if (blk >= p.max_blocks) continue;

        if (blk >= n_complete) {
            if (lid == 0u) scores_out[out_row_base + ulong(blk)] = -INFINITY;
            continue;
        }
        /* Strict block bounds guard before address formation. */
        ulong k_row = ulong(blk) * ulong(r) + ulong(r - 1u);
        if (k_row >= ulong(C)) {
            if (lid == 0u) scores_out[out_row_base + ulong(blk)] = -INFINITY;
            continue;
        }

        ulong k_off = bc_b_base + k_row * ulong(D);
        float score_sum = 0.0f;

        if (fast_vec4 && D == 128u) {
            const device vec<T, 4> *k4 = reinterpret_cast<const device vec<T, 4> *>(block_cache + k_off);
            float4 kv0 = float4(k4[lid]);
            for (uint h = 0u; h < H_idx; h++) {
                const threadgroup float4 *q4 = reinterpret_cast<const threadgroup float4 *>(sm_q + h * 256u);
                float dp = simd_sum(dot(q4[lid], kv0));
                score_sum += isnan(dp) ? NAN : max(dp, 0.0f);
            }
        } else if (fast_vec4 && D == 256u) {
            const device vec<T, 4> *k4 = reinterpret_cast<const device vec<T, 4> *>(block_cache + k_off);
            float4 kv0 = float4(k4[lid]);
            float4 kv1 = float4(k4[lid + 32u]);
            for (uint h = 0u; h < H_idx; h++) {
                const threadgroup float4 *q4 = reinterpret_cast<const threadgroup float4 *>(sm_q + h * 256u);
                float dp = simd_sum(dot(q4[lid], kv0) + dot(q4[lid + 32u], kv1));
                score_sum += isnan(dp) ? NAN : max(dp, 0.0f);
            }
        } else {
            float k_reg[8];
            for (uint it = 0u; it < d_iters; it++) {
                uint c = lid + it * 32u;
                k_reg[it] = (c < D) ? float(block_cache[k_off + ulong(c)]) : 0.0f;
            }
            for (uint h = 0u; h < H_idx; h++) {
                const threadgroup float *qh = sm_q + h * 256u;
                float dp = 0.0f;
                for (uint it = 0u; it < d_iters; it++) {
                    uint c = lid + it * 32u;
                    if (c < D) dp = fma(qh[c], k_reg[it], dp);
                }
                float sdp = simd_sum(dp);
                score_sum += isnan(sdp) ? NAN : max(sdp, 0.0f);
            }
        }

        if (lid == 0u) {
            scores_out[out_row_base + ulong(blk)] = score_sum * inv_sqrt_d;
        }
    }
}

#define DEFINE_BLOCK_SCORE_RELU(SFX, T)                                                   \
kernel void dfm_m4_block_score_relu_##SFX(                                                \
    const device T *q_raw [[buffer(0)]],                                                  \
    const device T *q_gam [[buffer(1)]],                                                  \
    const device T *block_cache [[buffer(2)]],                                            \
    const device uchar *pos_buf [[buffer(3)]],                                            \
    device float *scores_out [[buffer(4)]],                                               \
    constant BlockScoreReluParams &p [[buffer(5)]],                                       \
    uint2 tgid [[threadgroup_position_in_grid]],                                          \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    alignas(16) threadgroup float sm_q[16 * 256];                                         \
    dfm_block_score_relu_impl<T>(                                                         \
        q_raw, q_gam, block_cache, pos_buf, scores_out, p, sm_q, tgid, sid, lid           \
    );                                                                                    \
}

DEFINE_BLOCK_SCORE_RELU(bf16, bfloat)
DEFINE_BLOCK_SCORE_RELU(f16,  half)
DEFINE_BLOCK_SCORE_RELU(f32,  float)

/* =========================================================================
 * Large Block Top-K Selection & Token Expansion (4-Pass 8-Bit Radix Select)
 * Deterministic smallest-index tie-breaking and ascending block order emit.
 * ========================================================================= */

static inline uint dfm_f32_to_ordered_u32(float f) {
    if (isnan(f)) return 0u;
    if (f == 0.0f) return 0x80000000u;
    uint u = as_type<uint>(f);
    return ((u & 0x80000000u) != 0u) ? (~u) : (u ^ 0x80000000u);
}

kernel void dfm_m4_topk_select_large_f32(
    const device float *scores [[buffer(0)]],
    const device uchar *pos_buf [[buffer(1)]],
    device uint *sel_idx_out [[buffer(2)]],
    constant TopkSelectLargeParams &p [[buffer(3)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sid [[simdgroup_index_in_threadgroup]],
    uint lid [[thread_index_in_simdgroup]]
) {
    ulong row = ulong(tgid_x);
    ulong bt_tot = ulong(p.B) * ulong(p.T);
    if (row >= bt_tot) return;

    uint t = uint(row % ulong(p.T));
    uint r = p.compress_ratio;
    uint K = p.block_topk;
    uint C = p.capacity;
    uint sel_len = (K + 1u) * r;
    bool has_pos_buf = (p.flags & 1u) != 0u;
    bool pos_is_s32 = (p.flags & 2u) != 0u;

    long base_pos = has_pos_buf
        ? (pos_is_s32 ? long(*reinterpret_cast<const device int *>(pos_buf))
                      : *reinterpret_cast<const device long *>(pos_buf))
        : long(p.pos_static);

    uint vis = dfm_clamp_pos_add(base_pos, ulong(t) + 1ul, C);
    uint n_complete = vis / r;
    if (n_complete > p.max_blocks) n_complete = p.max_blocks;

    ulong out_base = row * ulong(sel_len);

    /* Fast path: per-query visible prefix fits in budget (within sel_len) or <= K complete blocks. */
    if (n_complete <= K ||
        (p.budget > 0u && vis <= p.budget && ulong(vis) <= ulong(sel_len))) {
        for (ulong slot = ulong(tid); slot < ulong(sel_len); slot += 256ul) {
            uint blk_pos = uint(slot / ulong(r));
            uint off = uint(slot - ulong(blk_pos) * ulong(r));
            uint val = 0xFFFFFFFFu;
            if (blk_pos < n_complete) {
                ulong tok = ulong(blk_pos) * ulong(r) + ulong(off);
                if (tok < ulong(vis) && tok < ulong(C)) val = uint(tok);
            } else if (blk_pos == K) {
                ulong tok = ulong(n_complete) * ulong(r) + ulong(off);
                if (tok < ulong(vis) && tok < ulong(C)) val = uint(tok);
            }
            sel_idx_out[out_base + slot] = val;
        }
        return;
    }

    threadgroup atomic_uint sm_hist[256];
    threadgroup uint sm_sg_eq[8];
    threadgroup uint sm_sg_tk[8];
    threadgroup uint sm_win[4];

    const device float *row_scores = scores + row * ulong(p.max_blocks);

    uint prefix = 0u;
    uint mask = 0u;
    uint rem_k = K;
    uint gt_count = 0u;

    /* 4-pass 8-bit MSB radix select to locate exact K-th largest score key. */
    for (uint pass = 0u; pass < 4u; pass++) {
        uint shift = 24u - pass * 8u;
        atomic_store_explicit(&sm_hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (ulong i = ulong(tid); i < ulong(n_complete); i += 256ul) {
            uint key = dfm_f32_to_ordered_u32(row_scores[i]);
            if ((key & mask) == prefix) {
                uint bucket = (key >> shift) & 0xFFu;
                atomic_fetch_add_explicit(&sm_hist[bucket], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint my_b = 255u - tid;
        uint my_cnt = atomic_load_explicit(&sm_hist[my_b], memory_order_relaxed);
        uint sg_incl = simd_prefix_inclusive_sum(my_cnt);
        if (lid == 31u) sm_sg_eq[sid] = sg_incl;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint sg_base = 0u;
        for (uint s = 0u; s < sid; s++) sg_base += sm_sg_eq[s];
        uint incl = sg_base + sg_incl;
        uint excl = incl - my_cnt;
        if (excl < rem_k && incl >= rem_k) {
            sm_win[0] = my_b;
            sm_win[1] = excl;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint win_b = sm_win[0];
        uint win_excl = sm_win[1];
        gt_count += win_excl;
        rem_k -= win_excl;
        prefix |= (win_b << shift);
        mask |= (0xFFu << shift);
    }

    uint thresh_key = prefix;
    uint eq_remaining = K - gt_count;
    uint out_emitted = 0u;

    /* Deterministic atomic-free chunked emit in ascending block index order. */
    for (ulong c0 = 0ul; c0 < ulong(n_complete); c0 += 256ul) {
        ulong blk = c0 + ulong(tid);
        bool valid = (blk < ulong(n_complete));
        float sv = valid ? row_scores[blk] : -INFINITY;
        uint key = valid ? dfm_f32_to_ordered_u32(sv) : 0u;
        bool is_gt = valid && (key > thresh_key);
        bool is_eq = valid && (key == thresh_key);

        uint eq_flag = is_eq ? 1u : 0u;
        uint eq_sg_incl = simd_prefix_inclusive_sum(eq_flag);
        if (lid == 31u) sm_sg_eq[sid] = eq_sg_incl;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint eq_sg_base = 0u;
        for (uint s = 0u; s < sid; s++) eq_sg_base += sm_sg_eq[s];
        uint eq_rank = eq_sg_base + eq_sg_incl - eq_flag;
        uint chunk_eq = 0u;
        for (uint s = 0u; s < 8u; s++) chunk_eq += sm_sg_eq[s];

        bool take_eq = is_eq && (eq_rank < eq_remaining);
        uint take = (is_gt || take_eq) ? 1u : 0u;
        uint tk_sg_incl = simd_prefix_inclusive_sum(take);
        if (lid == 31u) sm_sg_tk[sid] = tk_sg_incl;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint tk_sg_base = 0u;
        for (uint s = 0u; s < sid; s++) tk_sg_base += sm_sg_tk[s];
        uint take_rank = tk_sg_base + tk_sg_incl - take;
        uint chunk_take = 0u;
        for (uint s = 0u; s < 8u; s++) chunk_take += sm_sg_tk[s];

        if (take != 0u) {
            uint dst_blk = out_emitted + take_rank;
            if (dst_blk < K) {
                bool score_ok = (sv > -INFINITY) || isnan(sv);
                ulong dst_base = out_base + ulong(dst_blk) * ulong(r);
                for (uint o = 0u; o < r; o++) {
                    ulong tok = ulong(blk) * ulong(r) + ulong(o);
                    uint val = (score_ok && tok < ulong(vis) && tok < ulong(C)) ? uint(tok) : 0xFFFFFFFFu;
                    sel_idx_out[dst_base + ulong(o)] = val;
                }
            }
        }

        out_emitted += chunk_take;
        eq_remaining -= min(eq_remaining, chunk_eq);
        if (c0 + 256ul < ulong(n_complete)) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    /* Emit query's own partial tail block n_complete at block slot K. */
    if (tid < r) {
        ulong tok = ulong(n_complete) * ulong(r) + ulong(tid);
        uint val = (tok < ulong(vis) && tok < ulong(C)) ? uint(tok) : 0xFFFFFFFFu;
        sel_idx_out[out_base + ulong(K) * ulong(r) + ulong(tid)] = val;
    }
}
