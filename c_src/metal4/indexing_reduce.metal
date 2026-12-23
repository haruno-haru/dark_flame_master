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
