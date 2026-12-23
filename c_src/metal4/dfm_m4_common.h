#ifndef DFM_M4_COMMON_H
#define DFM_M4_COMMON_H

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;


static constant float DFM_LOG2E = 1.44269504088896340736f;

/* =========================================================================
 * POD Parameter Structs (<= 128 bytes each, bound at buffer(nargs))
 * ========================================================================= */

struct QmmParams {
    uint M;
    uint N;
    uint K;
    uint group_size;
    uint has_bias;
    uint epilogue;   /* 0: none, 1: separate residual, 2: in-place residual */
    uint pad0;
    uint pad1;
};

struct GemmParams {
    uint M;
    uint N;
    uint K;
    uint epilogue;
    uint batch_count;
    uint a_batch_stride;
    uint b_batch_stride;
    uint out_batch_stride;
};

struct RmsNormParams {
    uint rows;
    uint cols;
    uint has_gamma;
    uint cast_before_gamma;
    uint eps_bits;
    uint denom_bits;
    uint gamma_shift_bits;
    uint round_shift;
};

struct QkvPostParams {
    uint half_d;
    uint q_rows;
    uint kv_rows;
    uint flags; /* bit0:q_norm, bit1:k_norm, bit2:q_gam, bit3:k_gam, bit4:q_cbg, bit5:k_cbg,
                   bit6:cs_full, bit7:cos_last_unit, bit8:sin_last_unit, bit9:has_k_slice,
                   bit10:has_v_slice, bit11:has_dyn_start, bit12:dyn_is_s32 */
    uint q_slice_stride;
    uint q_slice_off;
    uint q_slice_heads;
    uint k_slice_stride;
    uint k_slice_off;
    uint k_slice_heads;
    uint v_slice_stride;
    uint v_slice_off;
    uint v_slice_heads;
    uint q_norm_eps_bits;
    uint q_norm_inv_denom_bits;
    uint k_norm_eps_bits;
    uint k_norm_inv_denom_bits;
    uint S;
    uint H_q;
    uint H_kv;
    uint cos_sb;
    uint cos_ss;
    uint cos_sh;
    uint sin_sb;
    uint sin_ss;
    uint sin_sh;
    ulong static_tbase;
    ulong dyn_stride;
    uint dyn_max_start;
    uint k_seq_dim;
};

struct FlashDecodeParams {
    uint B;
    uint H_q;
    uint H_kv;
    uint S_q;
    uint S_kv;
    uint D;
    uint num_splits;
    uint scale_bits;
    uint flags; /* bit0:bshd, bit1:has_mask, bit2:mask_batched, bit3:causal */
    uint pad0;
    uint pad1;
    uint pad2;
};

struct FlashPrefillParams {
    uint B;
    uint H_q;
    uint H_kv;
    uint S_q;
    uint S_kv;
    uint scale_bits;
    uint flags; /* bit0:bshd, bit1:causal, bit2:has_mask, bit3:mask_batched */
    uint pad0;
};

struct SplitSwigluParams {
    uint rows;
    uint src_last;
    uint dst_last;
    uint gate_off;
    uint up_off;
    uint flags; /* bit0: silu_on_up */
    uint pad0;
    uint pad1;
};

struct QuantDequantParams {
    uint rows;
    uint k_in;
    uint bits;       /* 4 or 8 */
    uint group_size; /* 32, 64, 128 */
    uint has_bias;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct Gather1DParams {
    uint num_indices;
    uint row_bytes;
    uint table_rows;
    uint idx_is_s32;
};

struct CopyBytesParams {
    ulong nbytes;
};

struct SliceNdParams {
    uint ndim;
    uint elem_bytes;
    uint total_elems;
    uint pad0;
    uint out_shape[6];
    uint in_strides[6];
    uint starts[6];
};

struct PutSliceNdParams {
    uint ndim;
    uint elem_bytes;
    uint total_elems;
    uint dyn_axis; /* 0xFF if none */
    uint dyn_max;
    uint dyn_is_s32;
    uint src_shape[6];
    uint dst_strides[6];
    uint starts[6];
};

struct IotaParams {
    uint total_elems;
    uint axis_len;
    uint inner_stride;
    uint pad0;
};

struct IotaMaskParams {
    uint total_elems;
    uint axis_len;
    uint inner_stride;
    uint cmp_op; /* 0: <=, 1: < */
    uint pos_is_s32;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct ElemBinaryParams {
    uint total_elems;
    uint op; /* 0:add, 1:sub, 2:mul, 3:div, 4:max, 5:min */
    uint a_is_scalar;
    uint b_is_scalar;
    uint scalar_b_bits;
    uint flags; /* bit0: b_is_const_scalar */
    uint pad0;
    uint pad1;
};

struct ElemUnaryParams {
    uint total_elems;
    uint op; /* 0:copy, 1:neg, 2:silu, 3:sigmoid, 4:exp, 5:rsqrt, 6:relu, 7:gelu_tanh, 8:abs, 9:sqrt */
    uint pad0;
    uint pad1;
};

struct CastParams {
    uint total_elems;
    uint src_code; /* 0:bf16, 1:f16, 2:f32, 3:s32, 4:s64, 5:u8, 6:u32 */
    uint dst_code;
    uint pad0;
};

struct ArgReduceParams {
    uint outer_size;
    uint red_size;
    uint in_dtype;   /* 0:bf16, 1:f16, 2:f32, 3:s32, 4:s64 */
    uint out_dtype;  /* 0:s64, 1:s32 */
    uint is_min;     /* 0:argmax, 1:argmin */
    uint tie_high;   /* 0:low, 1:high */
    uint num_splits; /* 2-stage split count (<= 64); 0 for single-stage */
    uint pad1;
};

struct QmmFusedParams {
    uint N;                /* output width: full N (rms) or dst_last (swiglu) */
    uint K;                /* reduction dim (K > 0, K % 64 == 0; K <= 4096 when rms) */
    uint w_rows;           /* total rows in packed weight matrix */
    uint has_bias;         /* 0: symmetric, 1: affine */
    uint gate_off;         /* gate row offset (0 when not swiglu) */
    uint up_off;           /* up row offset (0 when not swiglu) */
    uint flags;            /* bit0:silu_on_up, bit1:has_gamma, bit2:cast_before_gamma, bit3:round_shift */
    uint eps_bits;         /* f32 bits of RMSNorm eps */
    uint denom_bits;       /* f32 bits of RMSNorm denom */
    uint gamma_shift_bits; /* f32 bits of RMSNorm gamma_shift */
    uint pad0;
    uint pad1;
};

struct Conv1dDwParams {
    uint b;
    uint t;
    uint c;
    uint ksz;            /* 1 <= ksz <= 8 */
    uint dil;            /* dil >= 1 */
    uint flags;          /* bit0:ACT_SILU, bit1:HAS_BIAS, bit2:HAS_MASK, bit3:ROUND_CONV */
    uint x_tok_stride;   /* 0 -> c, else >= x_off + c */
    uint x_off;          /* 0 when x_tok_stride == 0 */
    uint out_tok_stride; /* 0 -> c, else >= c */
    uint state_rows;     /* (ksz - 1) * dil */
    uint pad0;
    uint pad1;
};

struct RmsNormExParams {
    uint rows;             /* outer rows (> 0) */
    uint cols;             /* total last-dim C (> 0) */
    uint group_size;       /* group size (> 0, cols % group_size == 0) */
    uint gamma_groups;     /* 0 if !HAS_GAMMA, else 1 or (cols / group_size) */
    uint flags;            /* bit0:HAS_GAMMA, bit1:CAST_BEFORE_GAMMA, bit2:ROUND_SHIFT,
                              bit3:HAS_PREADD, bit4:ROUND_PREADD, bit5:ROUND_BEFORE_GATE */
    uint gate_act;         /* 0:none, 1:sigmoid_f32, 2:silu_f32, 3:sigmoid_t */
    uint eps_bits;         /* f32 bits of RMSNorm eps */
    uint denom_bits;       /* f32 bits of RMSNorm denom */
    uint gamma_shift_bits; /* f32 bits of RMSNorm gamma_shift */
    uint pad0;
    uint pad1;
    uint pad2;
};

struct GatedDeltaParams {
    uint b;
    uint t;
    uint hk;
    uint hv;
    uint dk;
    uint dv;
    uint flags;           /* bit0:NORMALIZE_QK, bit1:DECAY_FROM_A, bit2:BETA_FROM_B,
                             bit3:BETA_IS_F32, bit4:ALOG_IS_F32, bit5:HAS_MASK, bit6:PACKED */
    uint qk_rms_eps_bits; /* f32 bits of (eps / dk), 0 when !NORMALIZE_QK */
    uint q_scale_bits;    /* f32 bits of q post-norm scale, 0 when !NORMALIZE_QK */
    uint k_scale_bits;    /* f32 bits of k post-norm scale, 0 when !NORMALIZE_QK */
    uint pad0;
    uint pad1;
};

struct QuantGatherW4Params {
    uint n_tok;
    uint dim;
    uint group_size;
    uint n_tables;
    uint n_arenas;
    uint idx_dtype;       /* 0: s32, 1: u32, 2: s64 */
    uint flags;           /* bit0: ARENA_MODE, bit1: HAS_BIAS, bit2: ZERO_OOB */
    uint pad0;
    uint table_rows[16];
};

struct TopKParams {
    uint rows;
    uint cols;
    uint k;               /* 1 <= k <= 32, k <= cols */
    uint norm_mode;       /* 0: none, 1: softmax, 2: sum */
    uint val_dtype;       /* 0: bf16, 1: f16, 2: f32 */
    uint idx_dtype;       /* 0: s32, 1: s64 */
    uint pad0;
    uint pad1;
};

struct GemmMixedParams {
    uint M;
    uint N;
    uint K;
    uint flags;           /* bit0: x_is_f32, bit1: trans_b, bit2: has_res, bit3: out_is_half, bit4: w_is_f16 */
    uint batch_count;
    uint a_batch_stride;
    uint b_batch_stride;
    uint out_batch_stride;
};

struct WeightedCombineParams {
    uint m_outer;
    uint k;
    uint d;
    uint x_dtype;         /* 0: bf16, 1: f16, 2: f32 */
    uint w_dtype;         /* 0: bf16, 1: f16, 2: f32 */
    uint res_dtype;       /* 0: bf16, 1: f16, 2: f32 */
    uint epilogue;        /* 0: no res, 1: separate res, 2: in-place res */
    uint pad0;
};

struct GatherQmmDecParams {
    uint pairs;
    uint E;
    uint N;
    uint K;
    uint m_lhs;
    uint t_dim;
    uint x_mode;          /* 0: broadcast_t, 1: per_pair, 2: lhs_indexed */
    uint has_bias;
    uint rhs_idx_is_s32;
    uint lhs_idx_is_s32;
    uint lanes_per_row;   /* 8, 16, or 32 */
    uint pad0;
};

struct GatherQmmGluParams {
    uint M;
    uint K_top;
    uint E;
    uint N;
    uint K;
    uint w_rows;
    uint gate_off;
    uint up_off;
    uint has_bias;
    uint is_paired;       /* 0: stacked single weight, 1: separate gate/up weights */
    uint idx_is_s32;
    uint flags;           /* bit0: silu_on_up */
    uint lanes_per_row;   /* 8, 16, or 32 */
    uint pad0;
};

struct GatherQmmCombineParams {
    uint M;
    uint K_top;
    uint E;
    uint N;
    uint K;
    uint has_bias;
    uint idx_is_s32;
    uint w_dtype;         /* 0: bf16, 1: f16, 2: f32 */
    uint res_dtype;       /* 0: bf16, 1: f16, 2: f32 */
    uint epilogue;        /* 0: no res, 1: separate res, 2: in-place res */
    uint lanes_per_row;   /* 8, 16, or 32 */
    uint pad0;
};

struct MoeRoutePlanParams {
    uint pairs;
    uint E;
    uint bm;
    uint max_tiles;
    uint idx_is_s32;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct GatherQmmExpertParams {
    uint pairs;
    uint E;
    uint N;
    uint K;
    uint m_lhs;
    uint t_dim;
    uint x_mode;          /* 0: broadcast_t, 1: per_pair, 2: lhs_indexed */
    uint has_bias;
    uint lhs_idx_is_s32;
    uint bm;
    uint max_tiles;
    uint pad0;
};


/* =========================================================================
 * Exact-F32 Quantized Unpack Helpers (zero BF16(z - 128*s) cancellation)
 * ========================================================================= */

static inline float4 dfm_unpack_w4_raw_lo4(uint w) {
    ushort4 nib = ushort4(
        ushort(w & 0xFu),
        ushort((w >> 4) & 0xFu),
        ushort((w >> 8) & 0xFu),
        ushort((w >> 12) & 0xFu)
    );
    return float4(as_type<bfloat4>(ushort4(0x4300u) | nib));
}

static inline float4 dfm_unpack_w4_raw_hi4(uint w) {
    ushort4 nib = ushort4(
        ushort((w >> 16) & 0xFu),
        ushort((w >> 20) & 0xFu),
        ushort((w >> 24) & 0xFu),
        ushort((w >> 28) & 0xFu)
    );
    return float4(as_type<bfloat4>(ushort4(0x4300u) | nib));
}

static inline float4 dfm_unpack_w4_lo4(uint w, float sub_bias) {
    return dfm_unpack_w4_raw_lo4(w) - sub_bias;
}

static inline float4 dfm_unpack_w4_hi4(uint w, float sub_bias) {
    return dfm_unpack_w4_raw_hi4(w) - sub_bias;
}

static inline float4 dfm_w4_step_aff_exact(
    uint4 wd,
    float sc,
    float bi,
    float4 xv0,
    float4 xv1,
    float4 xv2,
    float4 xv3,
    float4 xv4,
    float4 xv5,
    float4 xv6,
    float4 xv7,
    float4 acc
) {
    ushort lo = ushort(wd.x);
    ushort hi = ushort(wd.x >> 16);
    acc = fma(xv0, fma(float4(lo & 0xFu, (lo >> 4) & 0xFu, (lo >> 8) & 0xFu, lo >> 12), sc, bi), acc);
    acc = fma(xv1, fma(float4(hi & 0xFu, (hi >> 4) & 0xFu, (hi >> 8) & 0xFu, hi >> 12), sc, bi), acc);
    lo = ushort(wd.y);
    hi = ushort(wd.y >> 16);
    acc = fma(xv2, fma(float4(lo & 0xFu, (lo >> 4) & 0xFu, (lo >> 8) & 0xFu, lo >> 12), sc, bi), acc);
    acc = fma(xv3, fma(float4(hi & 0xFu, (hi >> 4) & 0xFu, (hi >> 8) & 0xFu, hi >> 12), sc, bi), acc);
    lo = ushort(wd.z);
    hi = ushort(wd.z >> 16);
    acc = fma(xv4, fma(float4(lo & 0xFu, (lo >> 4) & 0xFu, (lo >> 8) & 0xFu, lo >> 12), sc, bi), acc);
    acc = fma(xv5, fma(float4(hi & 0xFu, (hi >> 4) & 0xFu, (hi >> 8) & 0xFu, hi >> 12), sc, bi), acc);
    lo = ushort(wd.w);
    hi = ushort(wd.w >> 16);
    acc = fma(xv6, fma(float4(lo & 0xFu, (lo >> 4) & 0xFu, (lo >> 8) & 0xFu, lo >> 12), sc, bi), acc);
    acc = fma(xv7, fma(float4(hi & 0xFu, (hi >> 4) & 0xFu, (hi >> 8) & 0xFu, hi >> 12), sc, bi), acc);
    return acc;
}

static inline float4 dfm_w4_step_sym_exact(
    uint4 wd,
    float sc,
    float4 xv0,
    float4 xv1,
    float4 xv2,
    float4 xv3,
    float4 xv4,
    float4 xv5,
    float4 xv6,
    float4 xv7,
    float4 acc
) {
    ushort lo = ushort(wd.x);
    ushort hi = ushort(wd.x >> 16);
    acc = fma(xv0, float4(int(lo & 0xFu) - 8, int((lo >> 4) & 0xFu) - 8, int((lo >> 8) & 0xFu) - 8, int(lo >> 12) - 8) * sc, acc);
    acc = fma(xv1, float4(int(hi & 0xFu) - 8, int((hi >> 4) & 0xFu) - 8, int((hi >> 8) & 0xFu) - 8, int(hi >> 12) - 8) * sc, acc);
    lo = ushort(wd.y);
    hi = ushort(wd.y >> 16);
    acc = fma(xv2, float4(int(lo & 0xFu) - 8, int((lo >> 4) & 0xFu) - 8, int((lo >> 8) & 0xFu) - 8, int(lo >> 12) - 8) * sc, acc);
    acc = fma(xv3, float4(int(hi & 0xFu) - 8, int((hi >> 4) & 0xFu) - 8, int((hi >> 8) & 0xFu) - 8, int(hi >> 12) - 8) * sc, acc);
    lo = ushort(wd.z);
    hi = ushort(wd.z >> 16);
    acc = fma(xv4, float4(int(lo & 0xFu) - 8, int((lo >> 4) & 0xFu) - 8, int((lo >> 8) & 0xFu) - 8, int(lo >> 12) - 8) * sc, acc);
    acc = fma(xv5, float4(int(hi & 0xFu) - 8, int((hi >> 4) & 0xFu) - 8, int((hi >> 8) & 0xFu) - 8, int(hi >> 12) - 8) * sc, acc);
    lo = ushort(wd.w);
    hi = ushort(wd.w >> 16);
    acc = fma(xv6, float4(int(lo & 0xFu) - 8, int((lo >> 4) & 0xFu) - 8, int((lo >> 8) & 0xFu) - 8, int(lo >> 12) - 8) * sc, acc);
    acc = fma(xv7, float4(int(hi & 0xFu) - 8, int((hi >> 4) & 0xFu) - 8, int((hi >> 8) & 0xFu) - 8, int(hi >> 12) - 8) * sc, acc);
    return acc;
}

static inline float4 dfm_unpack_w8_4(uint w, float sub_bias) {
    return float4(
        float(w & 0xFFu),
        float((w >> 8) & 0xFFu),
        float((w >> 16) & 0xFFu),
        float((w >> 24) & 0xFFu)
    ) - sub_bias;
}

static inline uint dfm_qg_shift_w4(uint group_size) {
    return (group_size == 32u) ? 0u : ((group_size == 64u) ? 1u : 2u);
}

static inline uint dfm_qg_shift_w8(uint group_size) {
    return (group_size == 32u) ? 1u : ((group_size == 64u) ? 2u : 3u);
}

/* Overflow/underflow-safe F32 scaling by exp2(d_log2) across extreme score gaps with large V. */
static inline float dfm_scale_exp2_f32(float x, float d_log2) {
    if (!isfinite(x)) return x * exp2(d_log2);
    if (d_log2 > -120.0f) return x * exp2(d_log2);
    if (d_log2 >= -240.0f) {
        float s = exp2(d_log2 * 0.5f);
        return (x * s) * s;
    }
    if (d_log2 >= -360.0f) {
        float s = exp2(d_log2 * (1.0f / 3.0f));
        return ((x * s) * s) * s;
    }
    return 0.0f;
}

/* Shared RMSNorm reduction and gamma-application helpers (used by norm_rope and qmm_gemv). */
template <uint NSG>
static inline float dfm_rms_norm_inv_rms_sg(
    float local_sq,
    threadgroup float *sm_sq,
    uint sid,
    uint lid,
    float denom,
    float eps
) {
    float sq = simd_sum(local_sq);
    if (lid == 0u) sm_sq[sid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = simd_sum((lid < NSG) ? sm_sq[lid] : 0.0f);
    return rsqrt(tot * (1.0f / denom) + eps);
}

template <typename T>
static inline vec<T, 4> dfm_rms_norm_apply_vec4(
    float4 v,
    float inv_rms,
    const device vec<T, 4> *g4,
    uint c4,
    bool has_gamma,
    bool cbg,
    float g_shift,
    bool round_shift
) {
    using Vec4 = vec<T, 4>;
    float4 nv = v * inv_rms;
    if (has_gamma) {
        if (cbg) nv = float4(Vec4(nv));
        float4 gv = float4(g4[c4]);
        if (g_shift != 0.0f) {
            gv += g_shift;
            if (round_shift) gv = float4(Vec4(gv));
        }
        nv *= gv;
    }
    return Vec4(nv);
}

#endif /* DFM_M4_COMMON_H */
