#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

constant float DFM_LOG2E = 1.44269504088896340736f;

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

/* =========================================================================
 * Exact-F32 Quantized Unpack Helpers (zero BF16(z - 128*s) cancellation)
 * ========================================================================= */

inline float4 dfm_unpack_w4_raw_lo4(uint w) {
    ushort4 nib = ushort4(
        ushort(w & 0xFu),
        ushort((w >> 4) & 0xFu),
        ushort((w >> 8) & 0xFu),
        ushort((w >> 12) & 0xFu)
    );
    return float4(as_type<bfloat4>(ushort4(0x4300u) | nib));
}

inline float4 dfm_unpack_w4_raw_hi4(uint w) {
    ushort4 nib = ushort4(
        ushort((w >> 16) & 0xFu),
        ushort((w >> 20) & 0xFu),
        ushort((w >> 24) & 0xFu),
        ushort((w >> 28) & 0xFu)
    );
    return float4(as_type<bfloat4>(ushort4(0x4300u) | nib));
}

inline float4 dfm_unpack_w4_lo4(uint w, float sub_bias) {
    return dfm_unpack_w4_raw_lo4(w) - sub_bias;
}

inline float4 dfm_unpack_w4_hi4(uint w, float sub_bias) {
    return dfm_unpack_w4_raw_hi4(w) - sub_bias;
}

inline float4 dfm_unpack_w8_4(uint w, float sub_bias) {
    return float4(
        float(w & 0xFFu),
        float((w >> 8) & 0xFFu),
        float((w >> 16) & 0xFFu),
        float((w >> 24) & 0xFFu)
    ) - sub_bias;
}

inline uint dfm_qg_shift_w4(uint group_size) {
    return (group_size == 32u) ? 0u : ((group_size == 64u) ? 1u : 2u);
}

inline uint dfm_qg_shift_w8(uint group_size) {
    return (group_size == 32u) ? 1u : ((group_size == 64u) ? 2u : 3u);
}

/* =========================================================================
 * Group A1: W4 & W8 Quantized Decode GEMV (M <= 8, 128-bit coalesced)
 * ========================================================================= */

template <typename T, bool INPLACE>
static void dfm_qmm_w4_gemv_impl(
    const device T *x,
    const device uint *w_packed,
    const device T *scales,
    const device T *biases,
    const device T *res,
    device T *out,
    constant QmmParams &p,
    uint tgid_x,
    uint sid,
    uint lid
) {
    uint M = p.M;
    uint N = p.N;
    uint K = p.K;
    bool has_bias = (p.has_bias != 0u);
    uint epilogue = INPLACE ? 2u : p.epilogue;

    if (M == 1u) {
        /* NR=1 (1 output row per simdgroup, 4 rows/TG) for maximum Apple10 occupancy + shift-free W4 dot */
        uint r0 = tgid_x * 4u + sid;
        if (r0 >= N) return;

        if (K == 0u) {
            if (lid == 0u) {
                float v0 = 0.0f;
                if constexpr (INPLACE) {
                    v0 += float(out[r0]);
                } else if (epilogue == 1u) {
                    v0 += float(res[r0]);
                }
                out[r0] = T(v0);
            }
            return;
        }

        uint k_words = K >> 3;
        uint k_quads = K >> 5;
        uint num_groups = K / p.group_size;
        uint qg_shift = dfm_qg_shift_w4(p.group_size);

        const device uint4 *w4_r0 = reinterpret_cast<const device uint4 *>(w_packed + ulong(r0) * k_words);
        const device T *s_r0 = scales + ulong(r0) * num_groups;
        const device T *b_r0 = has_bias ? (biases + ulong(r0) * num_groups) : s_r0;

        float acc0 = 0.0f;
        float sub_bias = has_bias ? 128.0f : 136.0f;

        if constexpr (!is_same_v<T, float>) {
            if ((ulong(x) & 7ul) == 0ul) {
                using Vec4 = vec<T, 4>;
                const device Vec4 *x4 = reinterpret_cast<const device Vec4 *>(x);
                float4 acc4 = float4(0.0f);
                if (p.group_size == 64u && (K & 63u) == 0u) {
                    /* Amortized group-64 loop: dequantize each nibble with scale/bias before multiplying by x. */
                    for (uint g = lid; g < num_groups; g += 32u) {
                        uint q0 = g << 1;
                        uint4 wd0 = w4_r0[q0];
                        uint4 wd1 = w4_r0[q0 + 1u];
                        float sc = float(s_r0[g]);
                        float bi = has_bias ? float(b_r0[g]) : 0.0f;
                        uint xb = g << 4;

                        float4 w0 = has_bias ? fma(dfm_unpack_w4_lo4(wd0.x, sub_bias), sc, bi) : (dfm_unpack_w4_lo4(wd0.x, sub_bias) * sc);
                        float4 w1 = has_bias ? fma(dfm_unpack_w4_hi4(wd0.x, sub_bias), sc, bi) : (dfm_unpack_w4_hi4(wd0.x, sub_bias) * sc);
                        acc4 = fma(float4(x4[xb + 0u]), w0, acc4);
                        acc4 = fma(float4(x4[xb + 1u]), w1, acc4);

                        w0 = has_bias ? fma(dfm_unpack_w4_lo4(wd0.y, sub_bias), sc, bi) : (dfm_unpack_w4_lo4(wd0.y, sub_bias) * sc);
                        w1 = has_bias ? fma(dfm_unpack_w4_hi4(wd0.y, sub_bias), sc, bi) : (dfm_unpack_w4_hi4(wd0.y, sub_bias) * sc);
                        acc4 = fma(float4(x4[xb + 2u]), w0, acc4);
                        acc4 = fma(float4(x4[xb + 3u]), w1, acc4);

                        w0 = has_bias ? fma(dfm_unpack_w4_lo4(wd0.z, sub_bias), sc, bi) : (dfm_unpack_w4_lo4(wd0.z, sub_bias) * sc);
                        w1 = has_bias ? fma(dfm_unpack_w4_hi4(wd0.z, sub_bias), sc, bi) : (dfm_unpack_w4_hi4(wd0.z, sub_bias) * sc);
                        acc4 = fma(float4(x4[xb + 4u]), w0, acc4);
                        acc4 = fma(float4(x4[xb + 5u]), w1, acc4);

                        w0 = has_bias ? fma(dfm_unpack_w4_lo4(wd0.w, sub_bias), sc, bi) : (dfm_unpack_w4_lo4(wd0.w, sub_bias) * sc);
                        w1 = has_bias ? fma(dfm_unpack_w4_hi4(wd0.w, sub_bias), sc, bi) : (dfm_unpack_w4_hi4(wd0.w, sub_bias) * sc);
                        acc4 = fma(float4(x4[xb + 6u]), w0, acc4);
                        acc4 = fma(float4(x4[xb + 7u]), w1, acc4);

                        w0 = has_bias ? fma(dfm_unpack_w4_lo4(wd1.x, sub_bias), sc, bi) : (dfm_unpack_w4_lo4(wd1.x, sub_bias) * sc);
                        w1 = has_bias ? fma(dfm_unpack_w4_hi4(wd1.x, sub_bias), sc, bi) : (dfm_unpack_w4_hi4(wd1.x, sub_bias) * sc);
                        acc4 = fma(float4(x4[xb + 8u]), w0, acc4);
                        acc4 = fma(float4(x4[xb + 9u]), w1, acc4);

                        w0 = has_bias ? fma(dfm_unpack_w4_lo4(wd1.y, sub_bias), sc, bi) : (dfm_unpack_w4_lo4(wd1.y, sub_bias) * sc);
                        w1 = has_bias ? fma(dfm_unpack_w4_hi4(wd1.y, sub_bias), sc, bi) : (dfm_unpack_w4_hi4(wd1.y, sub_bias) * sc);
                        acc4 = fma(float4(x4[xb + 10u]), w0, acc4);
                        acc4 = fma(float4(x4[xb + 11u]), w1, acc4);

                        w0 = has_bias ? fma(dfm_unpack_w4_lo4(wd1.z, sub_bias), sc, bi) : (dfm_unpack_w4_lo4(wd1.z, sub_bias) * sc);
                        w1 = has_bias ? fma(dfm_unpack_w4_hi4(wd1.z, sub_bias), sc, bi) : (dfm_unpack_w4_hi4(wd1.z, sub_bias) * sc);
                        acc4 = fma(float4(x4[xb + 12u]), w0, acc4);
                        acc4 = fma(float4(x4[xb + 13u]), w1, acc4);

                        w0 = has_bias ? fma(dfm_unpack_w4_lo4(wd1.w, sub_bias), sc, bi) : (dfm_unpack_w4_lo4(wd1.w, sub_bias) * sc);
                        w1 = has_bias ? fma(dfm_unpack_w4_hi4(wd1.w, sub_bias), sc, bi) : (dfm_unpack_w4_hi4(wd1.w, sub_bias) * sc);
                        acc4 = fma(float4(x4[xb + 14u]), w0, acc4);
                        acc4 = fma(float4(x4[xb + 15u]), w1, acc4);
                    }
                } else {
                    for (uint q = lid; q < k_quads; q += 32u) {
                        uint g = q >> qg_shift;
                        uint4 wd = w4_r0[q];
                        float sc = float(s_r0[g]);
                        float bi = has_bias ? float(b_r0[g]) : 0.0f;
                        uint xb = q << 3;

                        float4 w0 = has_bias ? fma(dfm_unpack_w4_lo4(wd.x, sub_bias), sc, bi) : (dfm_unpack_w4_lo4(wd.x, sub_bias) * sc);
                        float4 w1 = has_bias ? fma(dfm_unpack_w4_hi4(wd.x, sub_bias), sc, bi) : (dfm_unpack_w4_hi4(wd.x, sub_bias) * sc);
                        acc4 = fma(float4(x4[xb + 0u]), w0, acc4);
                        acc4 = fma(float4(x4[xb + 1u]), w1, acc4);

                        w0 = has_bias ? fma(dfm_unpack_w4_lo4(wd.y, sub_bias), sc, bi) : (dfm_unpack_w4_lo4(wd.y, sub_bias) * sc);
                        w1 = has_bias ? fma(dfm_unpack_w4_hi4(wd.y, sub_bias), sc, bi) : (dfm_unpack_w4_hi4(wd.y, sub_bias) * sc);
                        acc4 = fma(float4(x4[xb + 2u]), w0, acc4);
                        acc4 = fma(float4(x4[xb + 3u]), w1, acc4);

                        w0 = has_bias ? fma(dfm_unpack_w4_lo4(wd.z, sub_bias), sc, bi) : (dfm_unpack_w4_lo4(wd.z, sub_bias) * sc);
                        w1 = has_bias ? fma(dfm_unpack_w4_hi4(wd.z, sub_bias), sc, bi) : (dfm_unpack_w4_hi4(wd.z, sub_bias) * sc);
                        acc4 = fma(float4(x4[xb + 4u]), w0, acc4);
                        acc4 = fma(float4(x4[xb + 5u]), w1, acc4);

                        w0 = has_bias ? fma(dfm_unpack_w4_lo4(wd.w, sub_bias), sc, bi) : (dfm_unpack_w4_lo4(wd.w, sub_bias) * sc);
                        w1 = has_bias ? fma(dfm_unpack_w4_hi4(wd.w, sub_bias), sc, bi) : (dfm_unpack_w4_hi4(wd.w, sub_bias) * sc);
                        acc4 = fma(float4(x4[xb + 6u]), w0, acc4);
                        acc4 = fma(float4(x4[xb + 7u]), w1, acc4);
                    }
                }
                acc0 = (acc4.x + acc4.y) + (acc4.z + acc4.w);
            } else {
                for (uint q = lid; q < k_quads; q += 32u) {
                    uint k_off = q << 5;
                    uint g = q >> qg_shift;
                    uint4 wd = w4_r0[q];
                    float sc = float(s_r0[g]);
                    float bi = has_bias ? float(b_r0[g]) : 0.0f;
                    float4 w0 = has_bias ? fma(dfm_unpack_w4_lo4(wd.x, sub_bias), sc, bi) : (dfm_unpack_w4_lo4(wd.x, sub_bias) * sc);
                    float4 w1 = has_bias ? fma(dfm_unpack_w4_hi4(wd.x, sub_bias), sc, bi) : (dfm_unpack_w4_hi4(wd.x, sub_bias) * sc);
                    float4 w2 = has_bias ? fma(dfm_unpack_w4_lo4(wd.y, sub_bias), sc, bi) : (dfm_unpack_w4_lo4(wd.y, sub_bias) * sc);
                    float4 w3 = has_bias ? fma(dfm_unpack_w4_hi4(wd.y, sub_bias), sc, bi) : (dfm_unpack_w4_hi4(wd.y, sub_bias) * sc);
                    float4 w4 = has_bias ? fma(dfm_unpack_w4_lo4(wd.z, sub_bias), sc, bi) : (dfm_unpack_w4_lo4(wd.z, sub_bias) * sc);
                    float4 w5 = has_bias ? fma(dfm_unpack_w4_hi4(wd.z, sub_bias), sc, bi) : (dfm_unpack_w4_hi4(wd.z, sub_bias) * sc);
                    float4 w6 = has_bias ? fma(dfm_unpack_w4_lo4(wd.w, sub_bias), sc, bi) : (dfm_unpack_w4_lo4(wd.w, sub_bias) * sc);
                    float4 w7 = has_bias ? fma(dfm_unpack_w4_hi4(wd.w, sub_bias), sc, bi) : (dfm_unpack_w4_hi4(wd.w, sub_bias) * sc);
                    float4 d = float4(x[k_off + 0],  x[k_off + 1],  x[k_off + 2],  x[k_off + 3]) * w0;
                    d = fma(float4(x[k_off + 4],  x[k_off + 5],  x[k_off + 6],  x[k_off + 7]), w1, d);
                    d = fma(float4(x[k_off + 8],  x[k_off + 9],  x[k_off + 10], x[k_off + 11]), w2, d);
                    d = fma(float4(x[k_off + 12], x[k_off + 13], x[k_off + 14], x[k_off + 15]), w3, d);
                    d = fma(float4(x[k_off + 16], x[k_off + 17], x[k_off + 18], x[k_off + 19]), w4, d);
                    d = fma(float4(x[k_off + 20], x[k_off + 21], x[k_off + 22], x[k_off + 23]), w5, d);
                    d = fma(float4(x[k_off + 24], x[k_off + 25], x[k_off + 26], x[k_off + 27]), w6, d);
                    d = fma(float4(x[k_off + 28], x[k_off + 29], x[k_off + 30], x[k_off + 31]), w7, d);
                    acc0 += (d.x + d.y) + (d.z + d.w);
                }
            }
        } else {
            for (uint q = lid; q < k_quads; q += 32u) {
                uint k_off = q << 5;
                uint g = q >> qg_shift;
                uint4 wd = w4_r0[q];
                float sc = float(s_r0[g]);
                float bi = has_bias ? float(b_r0[g]) : 0.0f;
                float4 w0 = has_bias ? fma(dfm_unpack_w4_lo4(wd.x, sub_bias), sc, bi) : (dfm_unpack_w4_lo4(wd.x, sub_bias) * sc);
                float4 w1 = has_bias ? fma(dfm_unpack_w4_hi4(wd.x, sub_bias), sc, bi) : (dfm_unpack_w4_hi4(wd.x, sub_bias) * sc);
                float4 w2 = has_bias ? fma(dfm_unpack_w4_lo4(wd.y, sub_bias), sc, bi) : (dfm_unpack_w4_lo4(wd.y, sub_bias) * sc);
                float4 w3 = has_bias ? fma(dfm_unpack_w4_hi4(wd.y, sub_bias), sc, bi) : (dfm_unpack_w4_hi4(wd.y, sub_bias) * sc);
                float4 w4 = has_bias ? fma(dfm_unpack_w4_lo4(wd.z, sub_bias), sc, bi) : (dfm_unpack_w4_lo4(wd.z, sub_bias) * sc);
                float4 w5 = has_bias ? fma(dfm_unpack_w4_hi4(wd.z, sub_bias), sc, bi) : (dfm_unpack_w4_hi4(wd.z, sub_bias) * sc);
                float4 w6 = has_bias ? fma(dfm_unpack_w4_lo4(wd.w, sub_bias), sc, bi) : (dfm_unpack_w4_lo4(wd.w, sub_bias) * sc);
                float4 w7 = has_bias ? fma(dfm_unpack_w4_hi4(wd.w, sub_bias), sc, bi) : (dfm_unpack_w4_hi4(wd.w, sub_bias) * sc);
                float4 x0 = float4(x[k_off + 0],  x[k_off + 1],  x[k_off + 2],  x[k_off + 3]);
                float4 x1 = float4(x[k_off + 4],  x[k_off + 5],  x[k_off + 6],  x[k_off + 7]);
                float4 x2 = float4(x[k_off + 8],  x[k_off + 9],  x[k_off + 10], x[k_off + 11]);
                float4 x3 = float4(x[k_off + 12], x[k_off + 13], x[k_off + 14], x[k_off + 15]);
                float4 x4v = float4(x[k_off + 16], x[k_off + 17], x[k_off + 18], x[k_off + 19]);
                float4 x5 = float4(x[k_off + 20], x[k_off + 21], x[k_off + 22], x[k_off + 23]);
                float4 x6 = float4(x[k_off + 24], x[k_off + 25], x[k_off + 26], x[k_off + 27]);
                float4 x7 = float4(x[k_off + 28], x[k_off + 29], x[k_off + 30], x[k_off + 31]);
                float4 d = x0 * w0;
                d = fma(x1, w1, d);
                d = fma(x2, w2, d);
                d = fma(x3, w3, d);
                d = fma(x4v, w4, d);
                d = fma(x5, w5, d);
                d = fma(x6, w6, d);
                d = fma(x7, w7, d);
                acc0 += (d.x + d.y) + (d.z + d.w);
            }
        }

        acc0 = simd_sum(acc0);

        if (lid == 0u) {
            if constexpr (INPLACE) {
                acc0 += float(out[r0]);
            } else if (epilogue == 1u) {
                acc0 += float(res[r0]);
            }
            out[r0] = T(acc0);
        }
        return;
    }

    /* Multi-row decode (2 <= M <= 8): 1 output row per simdgroup, reuse unpacked weights across M */
    uint r = tgid_x * 4u + sid;
    if (r >= N) return;

    if (K == 0u) {
        if (lid == 0u) {
            for (uint m = 0u; m < M; m++) {
                ulong o_idx = ulong(m) * N + r;
                float v = 0.0f;
                if constexpr (INPLACE) {
                    v += float(out[o_idx]);
                } else if (epilogue == 1u) {
                    v += float(res[o_idx]);
                }
                out[o_idx] = T(v);
            }
        }
        return;
    }

    uint k_words = K >> 3;
    uint k_quads = K >> 5;
    uint num_groups = K / p.group_size;
    uint qg_shift = dfm_qg_shift_w4(p.group_size);
    float sub_bias = has_bias ? 128.0f : 136.0f;

    const device uint4 *w4_r = reinterpret_cast<const device uint4 *>(w_packed + ulong(r) * k_words);
    const device T *s_r = scales + ulong(r) * num_groups;
    const device T *b_r = has_bias ? (biases + ulong(r) * num_groups) : s_r;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint q = lid; q < k_quads; q += 32u) {
        uint k_off = q << 5;
        uint g = q >> qg_shift;
        uint4 wd = w4_r[q];
        float sc = float(s_r[g]);
        float bi = has_bias ? float(b_r[g]) : 0.0f;

        float4 w0 = has_bias ? fma(dfm_unpack_w4_lo4(wd.x, sub_bias), sc, bi) : (dfm_unpack_w4_lo4(wd.x, sub_bias) * sc);
        float4 w1 = has_bias ? fma(dfm_unpack_w4_hi4(wd.x, sub_bias), sc, bi) : (dfm_unpack_w4_hi4(wd.x, sub_bias) * sc);
        float4 w2 = has_bias ? fma(dfm_unpack_w4_lo4(wd.y, sub_bias), sc, bi) : (dfm_unpack_w4_lo4(wd.y, sub_bias) * sc);
        float4 w3 = has_bias ? fma(dfm_unpack_w4_hi4(wd.y, sub_bias), sc, bi) : (dfm_unpack_w4_hi4(wd.y, sub_bias) * sc);
        float4 w4 = has_bias ? fma(dfm_unpack_w4_lo4(wd.z, sub_bias), sc, bi) : (dfm_unpack_w4_lo4(wd.z, sub_bias) * sc);
        float4 w5 = has_bias ? fma(dfm_unpack_w4_hi4(wd.z, sub_bias), sc, bi) : (dfm_unpack_w4_hi4(wd.z, sub_bias) * sc);
        float4 w6 = has_bias ? fma(dfm_unpack_w4_lo4(wd.w, sub_bias), sc, bi) : (dfm_unpack_w4_lo4(wd.w, sub_bias) * sc);
        float4 w7 = has_bias ? fma(dfm_unpack_w4_hi4(wd.w, sub_bias), sc, bi) : (dfm_unpack_w4_hi4(wd.w, sub_bias) * sc);

        for (uint m = 0u; m < M; m++) {
            const device T *xm = x + ulong(m) * K + k_off;
            float4 d = float4(xm[0], xm[1], xm[2], xm[3]) * w0;
            d = fma(float4(xm[4], xm[5], xm[6], xm[7]), w1, d);
            d = fma(float4(xm[8], xm[9], xm[10], xm[11]), w2, d);
            d = fma(float4(xm[12], xm[13], xm[14], xm[15]), w3, d);
            d = fma(float4(xm[16], xm[17], xm[18], xm[19]), w4, d);
            d = fma(float4(xm[20], xm[21], xm[22], xm[23]), w5, d);
            d = fma(float4(xm[24], xm[25], xm[26], xm[27]), w6, d);
            d = fma(float4(xm[28], xm[29], xm[30], xm[31]), w7, d);
            acc[m] += (d.x + d.y) + (d.z + d.w);
        }
    }

    for (uint m = 0u; m < M; m++) {
        float v = simd_sum(acc[m]);
        if (lid == 0u) {
            ulong o_idx = ulong(m) * N + r;
            if constexpr (INPLACE) {
                v += float(out[o_idx]);
            } else if (epilogue == 1u) {
                v += float(res[o_idx]);
            }
            out[o_idx] = T(v);
        }
    }
}

template <typename T, bool INPLACE>
static void dfm_qmm_w8_gemv_impl(
    const device T *x,
    const device uint *w_packed,
    const device T *scales,
    const device T *biases,
    const device T *res,
    device T *out,
    constant QmmParams &p,
    uint tgid_x,
    uint sid,
    uint lid
) {
    uint M = p.M;
    uint N = p.N;
    uint K = p.K;
    bool has_bias = (p.has_bias != 0u);
    uint epilogue = INPLACE ? 2u : p.epilogue;

    if (M == 1u) {
        uint r0 = (tgid_x * 4u + sid) * 2u;
        uint r1 = r0 + 1u;
        if (r0 >= N) return;

        if (K == 0u) {
            if (lid == 0u) {
                float v0 = 0.0f;
                if constexpr (INPLACE) v0 += float(out[r0]);
                else if (epilogue == 1u) v0 += float(res[r0]);
                out[r0] = T(v0);
                if (r1 < N) {
                    float v1 = 0.0f;
                    if constexpr (INPLACE) v1 += float(out[r1]);
                    else if (epilogue == 1u) v1 += float(res[r1]);
                    out[r1] = T(v1);
                }
            }
            return;
        }

        uint k_words = K >> 2;
        uint k_quads = K >> 4;
        uint num_groups = K / p.group_size;
        uint qg_shift = dfm_qg_shift_w8(p.group_size);
        float sub_bias = has_bias ? 0.0f : 128.0f;
        bool has_r1 = (r1 < N);

        const device uint4 *w4_r0 = reinterpret_cast<const device uint4 *>(w_packed + ulong(r0) * k_words);
        const device uint4 *w4_r1 = has_r1
            ? reinterpret_cast<const device uint4 *>(w_packed + ulong(r1) * k_words)
            : w4_r0;
        const device T *s_r0 = scales + ulong(r0) * num_groups;
        const device T *s_r1 = has_r1 ? (scales + ulong(r1) * num_groups) : s_r0;
        const device T *b_r0 = has_bias ? (biases + ulong(r0) * num_groups) : s_r0;
        const device T *b_r1 = (has_bias && has_r1) ? (biases + ulong(r1) * num_groups) : b_r0;

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (uint q = lid; q < k_quads; q += 32u) {
            uint k_off = q << 4;
            uint g = q >> qg_shift;

            float4 x0 = float4(x[k_off + 0],  x[k_off + 1],  x[k_off + 2],  x[k_off + 3]);
            float4 x1 = float4(x[k_off + 4],  x[k_off + 5],  x[k_off + 6],  x[k_off + 7]);
            float4 x2 = float4(x[k_off + 8],  x[k_off + 9],  x[k_off + 10], x[k_off + 11]);
            float4 x3 = float4(x[k_off + 12], x[k_off + 13], x[k_off + 14], x[k_off + 15]);

            {
                uint4 wd = w4_r0[q];
                float sc = float(s_r0[g]);
                float bi = has_bias ? float(b_r0[g]) : 0.0f;
                float4 w0 = has_bias ? fma(dfm_unpack_w8_4(wd.x, sub_bias), sc, bi) : (dfm_unpack_w8_4(wd.x, sub_bias) * sc);
                float4 w1 = has_bias ? fma(dfm_unpack_w8_4(wd.y, sub_bias), sc, bi) : (dfm_unpack_w8_4(wd.y, sub_bias) * sc);
                float4 w2 = has_bias ? fma(dfm_unpack_w8_4(wd.z, sub_bias), sc, bi) : (dfm_unpack_w8_4(wd.z, sub_bias) * sc);
                float4 w3 = has_bias ? fma(dfm_unpack_w8_4(wd.w, sub_bias), sc, bi) : (dfm_unpack_w8_4(wd.w, sub_bias) * sc);
                float4 d = x0 * w0;
                d = fma(x1, w1, d);
                d = fma(x2, w2, d);
                d = fma(x3, w3, d);
                acc0 += (d.x + d.y) + (d.z + d.w);
            }
            if (has_r1) {
                uint4 wd = w4_r1[q];
                float sc = float(s_r1[g]);
                float bi = has_bias ? float(b_r1[g]) : 0.0f;
                float4 w0 = has_bias ? fma(dfm_unpack_w8_4(wd.x, sub_bias), sc, bi) : (dfm_unpack_w8_4(wd.x, sub_bias) * sc);
                float4 w1 = has_bias ? fma(dfm_unpack_w8_4(wd.y, sub_bias), sc, bi) : (dfm_unpack_w8_4(wd.y, sub_bias) * sc);
                float4 w2 = has_bias ? fma(dfm_unpack_w8_4(wd.z, sub_bias), sc, bi) : (dfm_unpack_w8_4(wd.z, sub_bias) * sc);
                float4 w3 = has_bias ? fma(dfm_unpack_w8_4(wd.w, sub_bias), sc, bi) : (dfm_unpack_w8_4(wd.w, sub_bias) * sc);
                float4 d = x0 * w0;
                d = fma(x1, w1, d);
                d = fma(x2, w2, d);
                d = fma(x3, w3, d);
                acc1 += (d.x + d.y) + (d.z + d.w);
            }
        }

        acc0 = simd_sum(acc0);
        if (has_r1) acc1 = simd_sum(acc1);

        if (lid == 0u) {
            if constexpr (INPLACE) acc0 += float(out[r0]);
            else if (epilogue == 1u) acc0 += float(res[r0]);
            out[r0] = T(acc0);
            if (has_r1) {
                if constexpr (INPLACE) acc1 += float(out[r1]);
                else if (epilogue == 1u) acc1 += float(res[r1]);
                out[r1] = T(acc1);
            }
        }
        return;
    }

    uint r = tgid_x * 4u + sid;
    if (r >= N) return;

    if (K == 0u) {
        if (lid == 0u) {
            for (uint m = 0u; m < M; m++) {
                ulong o_idx = ulong(m) * N + r;
                float v = 0.0f;
                if constexpr (INPLACE) v += float(out[o_idx]);
                else if (epilogue == 1u) v += float(res[o_idx]);
                out[o_idx] = T(v);
            }
        }
        return;
    }

    uint k_words = K >> 2;
    uint k_quads = K >> 4;
    uint num_groups = K / p.group_size;
    uint qg_shift = dfm_qg_shift_w8(p.group_size);
    float sub_bias = has_bias ? 0.0f : 128.0f;

    const device uint4 *w4_r = reinterpret_cast<const device uint4 *>(w_packed + ulong(r) * k_words);
    const device T *s_r = scales + ulong(r) * num_groups;
    const device T *b_r = has_bias ? (biases + ulong(r) * num_groups) : s_r;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint q = lid; q < k_quads; q += 32u) {
        uint k_off = q << 4;
        uint g = q >> qg_shift;
        uint4 wd = w4_r[q];
        float sc = float(s_r[g]);
        float bi = has_bias ? float(b_r[g]) : 0.0f;
        float4 w0 = has_bias ? fma(dfm_unpack_w8_4(wd.x, sub_bias), sc, bi) : (dfm_unpack_w8_4(wd.x, sub_bias) * sc);
        float4 w1 = has_bias ? fma(dfm_unpack_w8_4(wd.y, sub_bias), sc, bi) : (dfm_unpack_w8_4(wd.y, sub_bias) * sc);
        float4 w2 = has_bias ? fma(dfm_unpack_w8_4(wd.z, sub_bias), sc, bi) : (dfm_unpack_w8_4(wd.z, sub_bias) * sc);
        float4 w3 = has_bias ? fma(dfm_unpack_w8_4(wd.w, sub_bias), sc, bi) : (dfm_unpack_w8_4(wd.w, sub_bias) * sc);

        for (uint m = 0u; m < M; m++) {
            const device T *xm = x + ulong(m) * K + k_off;
            float4 d = float4(xm[0], xm[1], xm[2], xm[3]) * w0;
            d = fma(float4(xm[4], xm[5], xm[6], xm[7]), w1, d);
            d = fma(float4(xm[8], xm[9], xm[10], xm[11]), w2, d);
            d = fma(float4(xm[12], xm[13], xm[14], xm[15]), w3, d);
            acc[m] += (d.x + d.y) + (d.z + d.w);
        }
    }

    for (uint m = 0u; m < M; m++) {
        float v = simd_sum(acc[m]);
        if (lid == 0u) {
            ulong o_idx = ulong(m) * N + r;
            if constexpr (INPLACE) v += float(out[o_idx]);
            else if (epilogue == 1u) v += float(res[o_idx]);
            out[o_idx] = T(v);
        }
    }
}

#define DEFINE_QMM_GEMV_KERNELS(SFX, T)                                                   \
kernel void dfm_m4_qmm_w4_gemv_##SFX(                                                     \
    const device T *x [[buffer(0)]],                                                      \
    const device uint *w [[buffer(1)]],                                                   \
    const device T *s [[buffer(2)]],                                                      \
    const device T *b [[buffer(3)]],                                                      \
    const device T *res [[buffer(4)]],                                                    \
    device T *out [[buffer(5)]],                                                          \
    constant QmmParams &p [[buffer(6)]],                                                  \
    uint tgid_x [[threadgroup_position_in_grid]],                                         \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    dfm_qmm_w4_gemv_impl<T, false>(x, w, s, b, res, out, p, tgid_x, sid, lid);            \
}                                                                                         \
kernel void dfm_m4_qmm_w4_gemv_##SFX##_inplace(                                           \
    const device T *x [[buffer(0)]],                                                      \
    const device uint *w [[buffer(1)]],                                                   \
    const device T *s [[buffer(2)]],                                                      \
    const device T *b [[buffer(3)]],                                                      \
    const device T *res [[buffer(4)]],                                                    \
    device T *out [[buffer(5)]],                                                          \
    constant QmmParams &p [[buffer(6)]],                                                  \
    uint tgid_x [[threadgroup_position_in_grid]],                                         \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    dfm_qmm_w4_gemv_impl<T, true>(x, w, s, b, res, out, p, tgid_x, sid, lid);             \
}                                                                                         \
kernel void dfm_m4_qmm_w8_gemv_##SFX(                                                     \
    const device T *x [[buffer(0)]],                                                      \
    const device uint *w [[buffer(1)]],                                                   \
    const device T *s [[buffer(2)]],                                                      \
    const device T *b [[buffer(3)]],                                                      \
    const device T *res [[buffer(4)]],                                                    \
    device T *out [[buffer(5)]],                                                          \
    constant QmmParams &p [[buffer(6)]],                                                  \
    uint tgid_x [[threadgroup_position_in_grid]],                                         \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    dfm_qmm_w8_gemv_impl<T, false>(x, w, s, b, res, out, p, tgid_x, sid, lid);            \
}                                                                                         \
kernel void dfm_m4_qmm_w8_gemv_##SFX##_inplace(                                           \
    const device T *x [[buffer(0)]],                                                      \
    const device uint *w [[buffer(1)]],                                                   \
    const device T *s [[buffer(2)]],                                                      \
    const device T *b [[buffer(3)]],                                                      \
    const device T *res [[buffer(4)]],                                                    \
    device T *out [[buffer(5)]],                                                          \
    constant QmmParams &p [[buffer(6)]],                                                  \
    uint tgid_x [[threadgroup_position_in_grid]],                                         \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    dfm_qmm_w8_gemv_impl<T, true>(x, w, s, b, res, out, p, tgid_x, sid, lid);             \
}

DEFINE_QMM_GEMV_KERNELS(bf16, bfloat)
DEFINE_QMM_GEMV_KERNELS(f16, half)
DEFINE_QMM_GEMV_KERNELS(f32, float)

/* =========================================================================
 * Group A2: W4 & W8 Quantized Prefill NAX matmul2d
 * ========================================================================= */

template <typename T, int BM, int BN, int BK, int SG_M, int SG_N, int BITS, bool INPLACE>
static void dfm_qmm_nax_impl(
    const device T *x,
    const device uint *w_packed,
    const device T *scales,
    const device T *biases,
    const device T *res,
    device T *out,
    constant QmmParams &p,
    threadgroup T *smem_b,
    uint2 tgid,
    uint tid,
    uint sid
) {
    constexpr int B_STRIDE = BK + 8;
    constexpr int SG_ROWS = BM / SG_M;
    constexpr int SG_COLS = BN / SG_N;

    uint M = p.M;
    uint N = p.N;
    uint K = p.K;
    if (M == 0u || N == 0u) return;
    /* L2 tile swizzle: group SWIZ N-tiles across all M-tiles so W stays hot in L2 */
    uint tiles_m = (M + uint(BM) - 1u) / uint(BM);
    uint tiles_n = (N + uint(BN) - 1u) / uint(BN);
    if (tgid.x >= tiles_n || tgid.y >= tiles_m) return;
    uint tm = tgid.y;
    uint tn = tgid.x;
    if (tiles_m > 1u && tiles_n > 1u) {
        constexpr uint SWIZ = 8u;
        uint lin = tgid.y * tiles_n + tgid.x;
        uint chunk_size = tiles_m * SWIZ;
        uint chunk_id = lin / chunk_size;
        uint rem = lin % chunk_size;
        uint n_base = chunk_id * SWIZ;
        uint cur_swiz = min(SWIZ, tiles_n - n_base);
        tm = rem / cur_swiz;
        tn = n_base + (rem % cur_swiz);
    }
    uint m0 = tm * uint(BM);
    uint n0 = tn * uint(BN);
    if (m0 >= M || n0 >= N) return;

    uint epilogue = INPLACE ? 2u : p.epilogue;

    if (K == 0u) {
        uint total = uint(BM) * uint(BN);
        for (uint idx = tid; idx < total; idx += 128u) {
            uint r = m0 + (idx / uint(BN));
            uint c = n0 + (idx % uint(BN));
            if (r < M && c < N) {
                ulong o_idx = ulong(r) * N + c;
                float v = 0.0f;
                if constexpr (INPLACE) v += float(out[o_idx]);
                else if (epilogue == 1u) v += float(res[o_idx]);
                out[o_idx] = T(v);
            }
        }
        return;
    }

    uint sg_m = sid / uint(SG_N);
    uint sg_n = sid % uint(SG_N);
    int sg_m_off = int(m0) + int(sg_m) * SG_ROWS;
    int sg_n_off = int(n0) + int(sg_n) * SG_COLS;

    constexpr auto desc = matmul2d_descriptor(
        SG_ROWS, SG_COLS, BK,
        false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroup> op;

    auto A_dev = tensor<device T, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device T *>(x), dextents<int32_t, 2>{int32_t(K), int32_t(M)}
    );
    auto B_smem = tensor<threadgroup T, extents<int32_t, B_STRIDE, BN>, tensor_inline>(
        smem_b, extents<int32_t, B_STRIDE, BN>()
    );

    auto A_proto = A_dev.slice(0, sg_m_off);
    auto B_sg = B_smem.template slice<BK, SG_COLS>(0, int(sg_n) * SG_COLS);
    auto c_coop = op.template get_destination_cooperative_tensor<decltype(A_proto), decltype(B_sg), float>();

    for (uint i = 0u; i < c_coop.get_capacity(); ++i) {
        if (c_coop.is_valid_element(i)) {
            c_coop[i] = 0.0f;
        }
    }

    bool has_bias = (p.has_bias != 0u);
    uint num_groups = K / p.group_size;
    uint k_words = (BITS == 4) ? (K >> 3) : (K >> 2);
    float sub_bias = (BITS == 4) ? (has_bias ? 128.0f : 136.0f) : (has_bias ? 0.0f : 128.0f);

    /* 128 threads cooperatively dequantize BN x BK into smem_b each K-tile */
    constexpr uint ELEMS_PER_T = uint((BN * BK) / 128);
    constexpr uint T_PER_ROW = uint(BK / ELEMS_PER_T);
    uint lr = tid / T_PER_ROW;
    uint lc = (tid % T_PER_ROW) * ELEMS_PER_T;

    for (uint k0 = 0u; k0 < K; k0 += uint(BK)) {
        uint gn = n0 + lr;
        uint gk = k0 + lc;
        threadgroup T *dst_row = smem_b + lr * uint(B_STRIDE) + lc;

        if (gn < N && gk < K) {
            if constexpr (BITS == 4) {
                uint g_idx = gk / p.group_size;
                float sc = float(scales[ulong(gn) * num_groups + g_idx]);
                float bi = has_bias ? float(biases[ulong(gn) * num_groups + g_idx]) : 0.0f;
                const device uint *wp = w_packed + ulong(gn) * k_words + (gk >> 3);

                if constexpr (ELEMS_PER_T == 32u && !is_same_v<T, float>) {
                    using Vec4 = vec<T, 4>;
                    if (k0 + uint(BK) <= K) {
                        uint4 wq = *reinterpret_cast<const device uint4 *>(wp);
                        threadgroup Vec4 *dst4 = reinterpret_cast<threadgroup Vec4 *>(dst_row);
                        dst4[0] = Vec4(has_bias ? fma(dfm_unpack_w4_lo4(wq.x, sub_bias), sc, bi) : (dfm_unpack_w4_lo4(wq.x, sub_bias) * sc));
                        dst4[1] = Vec4(has_bias ? fma(dfm_unpack_w4_hi4(wq.x, sub_bias), sc, bi) : (dfm_unpack_w4_hi4(wq.x, sub_bias) * sc));
                        dst4[2] = Vec4(has_bias ? fma(dfm_unpack_w4_lo4(wq.y, sub_bias), sc, bi) : (dfm_unpack_w4_lo4(wq.y, sub_bias) * sc));
                        dst4[3] = Vec4(has_bias ? fma(dfm_unpack_w4_hi4(wq.y, sub_bias), sc, bi) : (dfm_unpack_w4_hi4(wq.y, sub_bias) * sc));
                        dst4[4] = Vec4(has_bias ? fma(dfm_unpack_w4_lo4(wq.z, sub_bias), sc, bi) : (dfm_unpack_w4_lo4(wq.z, sub_bias) * sc));
                        dst4[5] = Vec4(has_bias ? fma(dfm_unpack_w4_hi4(wq.z, sub_bias), sc, bi) : (dfm_unpack_w4_hi4(wq.z, sub_bias) * sc));
                        dst4[6] = Vec4(has_bias ? fma(dfm_unpack_w4_lo4(wq.w, sub_bias), sc, bi) : (dfm_unpack_w4_lo4(wq.w, sub_bias) * sc));
                        dst4[7] = Vec4(has_bias ? fma(dfm_unpack_w4_hi4(wq.w, sub_bias), sc, bi) : (dfm_unpack_w4_hi4(wq.w, sub_bias) * sc));
                    } else {
                        for (uint wi = 0u; wi < 4u; wi++) {
                            uint k_cur = gk + wi * 8u;
                            if (k_cur < K) {
                                uint w = wp[wi];
                                float4 q0 = dfm_unpack_w4_lo4(w, sub_bias);
                                float4 q1 = dfm_unpack_w4_hi4(w, sub_bias);
                                float4 f0 = has_bias ? fma(q0, sc, bi) : (q0 * sc);
                                float4 f1 = has_bias ? fma(q1, sc, bi) : (q1 * sc);
                                threadgroup Vec4 *dst4 = reinterpret_cast<threadgroup Vec4 *>(dst_row + wi * 8u);
                                dst4[0] = Vec4(f0);
                                dst4[1] = Vec4(f1);
                            } else {
                                threadgroup Vec4 *dst4 = reinterpret_cast<threadgroup Vec4 *>(dst_row + wi * 8u);
                                dst4[0] = Vec4(T(0.0f));
                                dst4[1] = Vec4(T(0.0f));
                            }
                        }
                    }
                } else {
                    constexpr uint NW = ELEMS_PER_T / 8u;
                    for (uint wi = 0u; wi < NW; wi++) {
                        uint k_cur = gk + wi * 8u;
                        if (k_cur < K) {
                            uint w = wp[wi];
                            float4 q0 = dfm_unpack_w4_lo4(w, sub_bias);
                            float4 q1 = dfm_unpack_w4_hi4(w, sub_bias);
                            float4 f0 = has_bias ? fma(q0, sc, bi) : (q0 * sc);
                            float4 f1 = has_bias ? fma(q1, sc, bi) : (q1 * sc);
                            dst_row[wi * 8u + 0u] = T(f0.x);
                            dst_row[wi * 8u + 1u] = T(f0.y);
                            dst_row[wi * 8u + 2u] = T(f0.z);
                            dst_row[wi * 8u + 3u] = T(f0.w);
                            dst_row[wi * 8u + 4u] = T(f1.x);
                            dst_row[wi * 8u + 5u] = T(f1.y);
                            dst_row[wi * 8u + 6u] = T(f1.z);
                            dst_row[wi * 8u + 7u] = T(f1.w);
                        } else {
                            for (uint e = 0u; e < 8u; e++) dst_row[wi * 8u + e] = T(0.0f);
                        }
                    }
                }
            } else {
                uint g_idx = gk / p.group_size;
                float sc = float(scales[ulong(gn) * num_groups + g_idx]);
                float bi = has_bias ? float(biases[ulong(gn) * num_groups + g_idx]) : 0.0f;
                const device uint *wp = w_packed + ulong(gn) * k_words + (gk >> 2);

                if constexpr (ELEMS_PER_T == 32u && !is_same_v<T, float>) {
                    using Vec4 = vec<T, 4>;
                    if (k0 + uint(BK) <= K) {
                        uint4 wq0 = *reinterpret_cast<const device uint4 *>(wp);
                        uint4 wq1 = *reinterpret_cast<const device uint4 *>(wp + 4u);
                        threadgroup Vec4 *dst4 = reinterpret_cast<threadgroup Vec4 *>(dst_row);
                        dst4[0] = Vec4(has_bias ? fma(dfm_unpack_w8_4(wq0.x, sub_bias), sc, bi) : (dfm_unpack_w8_4(wq0.x, sub_bias) * sc));
                        dst4[1] = Vec4(has_bias ? fma(dfm_unpack_w8_4(wq0.y, sub_bias), sc, bi) : (dfm_unpack_w8_4(wq0.y, sub_bias) * sc));
                        dst4[2] = Vec4(has_bias ? fma(dfm_unpack_w8_4(wq0.z, sub_bias), sc, bi) : (dfm_unpack_w8_4(wq0.z, sub_bias) * sc));
                        dst4[3] = Vec4(has_bias ? fma(dfm_unpack_w8_4(wq0.w, sub_bias), sc, bi) : (dfm_unpack_w8_4(wq0.w, sub_bias) * sc));
                        dst4[4] = Vec4(has_bias ? fma(dfm_unpack_w8_4(wq1.x, sub_bias), sc, bi) : (dfm_unpack_w8_4(wq1.x, sub_bias) * sc));
                        dst4[5] = Vec4(has_bias ? fma(dfm_unpack_w8_4(wq1.y, sub_bias), sc, bi) : (dfm_unpack_w8_4(wq1.y, sub_bias) * sc));
                        dst4[6] = Vec4(has_bias ? fma(dfm_unpack_w8_4(wq1.z, sub_bias), sc, bi) : (dfm_unpack_w8_4(wq1.z, sub_bias) * sc));
                        dst4[7] = Vec4(has_bias ? fma(dfm_unpack_w8_4(wq1.w, sub_bias), sc, bi) : (dfm_unpack_w8_4(wq1.w, sub_bias) * sc));
                    } else {
                        for (uint wi = 0u; wi < 8u; wi++) {
                            uint k_cur = gk + wi * 4u;
                            threadgroup Vec4 *dst4 = reinterpret_cast<threadgroup Vec4 *>(dst_row + wi * 4u);
                            if (k_cur < K) {
                                float4 q0 = dfm_unpack_w8_4(wp[wi], sub_bias);
                                dst4[0] = Vec4(has_bias ? fma(q0, sc, bi) : (q0 * sc));
                            } else {
                                dst4[0] = Vec4(T(0.0f));
                            }
                        }
                    }
                } else {
                    constexpr uint NW = ELEMS_PER_T / 4u;
                    for (uint wi = 0u; wi < NW; wi++) {
                        uint k_cur = gk + wi * 4u;
                        if (k_cur < K) {
                            uint w = wp[wi];
                            float4 q0 = dfm_unpack_w8_4(w, sub_bias);
                            float4 f0 = has_bias ? fma(q0, sc, bi) : (q0 * sc);
                            dst_row[wi * 4u + 0u] = T(f0.x);
                            dst_row[wi * 4u + 1u] = T(f0.y);
                            dst_row[wi * 4u + 2u] = T(f0.z);
                            dst_row[wi * 4u + 3u] = T(f0.w);
                        } else {
                            for (uint e = 0u; e < 4u; e++) dst_row[wi * 4u + e] = T(0.0f);
                        }
                    }
                }
            }
        } else {
            for (uint e = 0u; e < ELEMS_PER_T; e++) {
                dst_row[e] = T(0.0f);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto A_sg = A_dev.slice(int32_t(k0), sg_m_off);
        op.run(A_sg, B_sg, c_coop);

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0u; i < c_coop.get_capacity(); ++i) {
        if (c_coop.is_valid_element(i)) {
            auto idx = c_coop.get_multidimensional_index(i);
            uint r = uint(sg_m_off + idx[1]);
            uint c = uint(sg_n_off + idx[0]);
            if (r < M && c < N) {
                ulong o_idx = ulong(r) * N + c;
                float v = c_coop[i];
                if constexpr (INPLACE) {
                    v += float(out[o_idx]);
                } else if (epilogue == 1u) {
                    v += float(res[o_idx]);
                }
                out[o_idx] = T(v);
            }
        }
    }
}

#define DEFINE_QMM_NAX_PAIR(NAME, T, BM, BN, BK, SGM, SGN, BITS)                          \
kernel void dfm_m4_qmm_##NAME(                                                            \
    const device T *x [[buffer(0)]],                                                      \
    const device uint *w [[buffer(1)]],                                                   \
    const device T *s [[buffer(2)]],                                                      \
    const device T *b [[buffer(3)]],                                                      \
    const device T *res [[buffer(4)]],                                                    \
    device T *out [[buffer(5)]],                                                          \
    constant QmmParams &p [[buffer(6)]],                                                  \
    uint2 tgid [[threadgroup_position_in_grid]],                                          \
    uint tid [[thread_index_in_threadgroup]],                                             \
    uint sid [[simdgroup_index_in_threadgroup]]                                           \
) {                                                                                       \
    threadgroup T smem_b[BN * (BK + 8)];                                                  \
    dfm_qmm_nax_impl<T, BM, BN, BK, SGM, SGN, BITS, false>(x, w, s, b, res, out, p, smem_b, tgid, tid, sid); \
}                                                                                         \
kernel void dfm_m4_qmm_##NAME##_inplace(                                                  \
    const device T *x [[buffer(0)]],                                                      \
    const device uint *w [[buffer(1)]],                                                   \
    const device T *s [[buffer(2)]],                                                      \
    const device T *b [[buffer(3)]],                                                      \
    const device T *res [[buffer(4)]],                                                    \
    device T *out [[buffer(5)]],                                                          \
    constant QmmParams &p [[buffer(6)]],                                                  \
    uint2 tgid [[threadgroup_position_in_grid]],                                          \
    uint tid [[thread_index_in_threadgroup]],                                             \
    uint sid [[simdgroup_index_in_threadgroup]]                                           \
) {                                                                                       \
    threadgroup T smem_b[BN * (BK + 8)];                                                  \
    dfm_qmm_nax_impl<T, BM, BN, BK, SGM, SGN, BITS, true>(x, w, s, b, res, out, p, smem_b, tgid, tid, sid);  \
}

DEFINE_QMM_NAX_PAIR(w4_nax_64x64_bf16,  bfloat,  64, 64, 64, 2, 2, 4)
DEFINE_QMM_NAX_PAIR(w4_nax_128x64_bf16, bfloat, 128, 64, 64, 2, 2, 4)
DEFINE_QMM_NAX_PAIR(w4_nax_32x64_bf16,  bfloat,  32, 64, 64, 1, 4, 4)
DEFINE_QMM_NAX_PAIR(w4_nax_64x64_f16,   half,    64, 64, 64, 2, 2, 4)
DEFINE_QMM_NAX_PAIR(w4_nax_128x64_f16,  half,   128, 64, 64, 2, 2, 4)
DEFINE_QMM_NAX_PAIR(w4_nax_32x64_f16,   half,    32, 64, 64, 1, 4, 4)
DEFINE_QMM_NAX_PAIR(w8_nax_64x64_bf16,  bfloat,  64, 64, 64, 2, 2, 8)
DEFINE_QMM_NAX_PAIR(w8_nax_64x64_f16,   half,    64, 64, 64, 2, 2, 8)
DEFINE_QMM_NAX_PAIR(w4_nax_32x64_f32,   float,   32, 64, 32, 1, 4, 4)
DEFINE_QMM_NAX_PAIR(w8_nax_32x64_f32,   float,   32, 64, 32, 1, 4, 8)

/* Software-pipelined double-buffered staged W4 NAX 64x64 (4x1 SGs, group_size=64, aligned N/K) */
__attribute__((always_inline)) static short2 dfm_nax_16x32_coord(uint lid) {
    short qid = short(lid >> 2);
    short fm = short((qid & 4) | ((lid >> 1) & 3));
    short fn = short(((qid & 2) | (lid & 1)) * 4);
    return short2(fn, fm);
}

template <typename T>
__attribute__((always_inline)) static void dfm_nax_mma_16x32x16(
    thread vec<float, 8> &c0,
    thread vec<float, 8> &c1,
    const thread vec<T, 8> &a,
    const thread vec<T, 8> &b0,
    const thread vec<T, 8> &b1
) {
    constexpr auto desc = matmul2d_descriptor(
        16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroup> op;
    auto ct_a = op.template get_left_input_cooperative_tensor<T, T, float>();
    auto ct_b = op.template get_right_input_cooperative_tensor<T, T, float>();
    auto ct_c = op.template get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 8; i++) ct_a[i] = a[i];
    #pragma clang loop unroll(full)
    for (short i = 0; i < 8; i++) { ct_b[i] = b0[i]; ct_b[8 + i] = b1[i]; }
    #pragma clang loop unroll(full)
    for (short i = 0; i < 8; i++) { ct_c[i] = c0[i]; ct_c[8 + i] = c1[i]; }
    op.run(ct_a, ct_b, ct_c);
    #pragma clang loop unroll(full)
    for (short i = 0; i < 8; i++) { c0[i] = ct_c[i]; c1[i] = ct_c[8 + i]; }
}

template <typename T, bool INPLACE>
__attribute__((always_inline)) static void dfm_qmm_w4_staged64_impl(
    const device T *x,
    const device uint *w_packed,
    const device T *scales,
    const device T *biases,
    const device T *res,
    device T *out,
    constant QmmParams &p,
    threadgroup T *Ws,
    uint2 tgid,
    uint sid,
    uint lid
) {
    constexpr int BM = 64, BN = 64, BK = 64, BK_pad = 72, tile_size = BN * BK_pad;
    using Vec4 = vec<T, 4>;
    using Vec8 = vec<T, 8>;

    int M = int(p.M);
    int N = int(p.N);
    int K = int(p.K);
    uint epilogue = INPLACE ? 2u : p.epilogue;

    int y_row = int(tgid.y) * BM;
    int y_col = int(tgid.x) * BN;
    if (y_row >= M || y_col >= N) return;

    short tid_lin = short(sid * 32u + lid);
    short bi = tid_lin >> 1;
    short bj = (tid_lin & 1) * 16;
    ulong gn = ulong(y_col + int(bi));
    int K_w = K >> 3;
    int K_g = K >> 6;
    const device uint *w_src = w_packed + gn * uint(K_w) + (bj >> 2);
    const device T *s_src = scales + gn * uint(K_g);
    const device T *b_src = biases + gn * uint(K_g);

    auto do_store = [&](const thread uint raw[4], T sc_t, T bi_t, threadgroup T *dst_base) {
        threadgroup Vec8 *d8 = reinterpret_cast<threadgroup Vec8 *>(dst_base + int(bi) * BK_pad + int(bj) * 2);
        float sc = float(sc_t);
        float bi_f = float(bi_t);
        #pragma clang loop unroll(full)
        for (short i = 0; i < 4; i++) {
            Vec4 a0 = Vec4(fma(dfm_unpack_w4_lo4(raw[i], 128.0f), sc, bi_f));
            Vec4 a1 = Vec4(fma(dfm_unpack_w4_hi4(raw[i], 128.0f), sc, bi_f));
            d8[i] = Vec8(a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w);
        }
    };

    int tile_rows = min(BM, M - y_row);
    int sm = 16 * int(sid);
    int rows = min(16, tile_rows - sm);
    short2 sc = dfm_nax_16x32_coord(lid);
    int r0 = min(sm + int(sc.y), tile_rows - 1);
    int r1 = min(sm + int(sc.y) + 8, tile_rows - 1);
    const device T *x0 = x + ulong(y_row + r0) * uint(K) + sc.x;
    const device T *x1 = x + ulong(y_row + r1) * uint(K) + sc.x;

    vec<float, 8> D[4];
    #pragma clang loop unroll(full)
    for (short n = 0; n < 4; n++) D[n] = vec<float, 8>(0.0f);

    Vec4 a_cur[4][2];
    Vec4 a_next[4][2];

    uint raw[4];
    T sc_t, bi_t;
    {
        #pragma clang loop unroll(full)
        for (short i = 0; i < 4; i++) raw[i] = w_src[i];
        int g = int(bj * 2) >> 6;
        sc_t = s_src[g];
        bi_t = b_src[g];
        do_store(raw, sc_t, bi_t, Ws);
    }
    if (rows > 0) {
        #pragma clang loop unroll(full)
        for (short s = 0; s < 4; s++) {
            a_cur[s][0] = *reinterpret_cast<const device Vec4 *>(x0 + s * 16);
            a_cur[s][1] = *reinterpret_cast<const device Vec4 *>(x1 + s * 16);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int k = 0, it = 0; k < K; k += BK, it++) {
        bool more = (k + BK < K);
        if (more) {
            const device uint *wp = w_src + ((k + BK) >> 3);
            #pragma clang loop unroll(full)
            for (short i = 0; i < 4; i++) raw[i] = wp[i];
            int g = (k + BK + int(bj * 2)) >> 6;
            sc_t = s_src[g];
            bi_t = b_src[g];
        }
        if (rows > 0) {
            int kn = more ? (k + BK) : k;
            #pragma clang loop unroll(full)
            for (short s = 0; s < 4; s++) {
                a_next[s][0] = *reinterpret_cast<const device Vec4 *>(x0 + kn + s * 16);
                a_next[s][1] = *reinterpret_cast<const device Vec4 *>(x1 + kn + s * 16);
            }
            const threadgroup T *ws = Ws + (it & 1) * tile_size + sc.y * BK_pad + sc.x;
            #pragma clang loop unroll(full)
            for (short s = 0; s < 4; s++) {
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; j += 2) {
                    const threadgroup T *p0 = ws + (j * 16) * BK_pad + s * 16;
                    const threadgroup T *p1 = p0 + 16 * BK_pad;
                    Vec8 b0, b1;
                    #pragma clang loop unroll(full)
                    for (short h = 0; h < 2; h++) {
                        Vec4 u0 = *reinterpret_cast<const threadgroup Vec4 *>(p0 + h * 8 * BK_pad);
                        Vec4 u1 = *reinterpret_cast<const threadgroup Vec4 *>(p1 + h * 8 * BK_pad);
                        #pragma clang loop unroll(full)
                        for (short c = 0; c < 4; c++) { b0[h * 4 + c] = u0[c]; b1[h * 4 + c] = u1[c]; }
                    }
                    Vec8 a;
                    #pragma clang loop unroll(full)
                    for (short c = 0; c < 4; c++) { a[c] = a_cur[s][0][c]; a[4 + c] = a_cur[s][1][c]; }
                    dfm_nax_mma_16x32x16<T>(D[j], D[j + 1], a, b0, b1);
                }
            }
            #pragma clang loop unroll(full)
            for (short s = 0; s < 4; s++) {
                a_cur[s][0] = a_next[s][0];
                a_cur[s][1] = a_next[s][1];
            }
        }
        if (more) {
            do_store(raw, sc_t, bi_t, Ws + ((it + 1) & 1) * tile_size);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (rows <= 0) return;
    int or0 = y_row + sm + int(sc.y);
    int or1 = or0 + 8;
    #pragma clang loop unroll(full)
    for (short n = 0; n < 4; n++) {
        int oc = y_col + n * 16 + int(sc.x);
        if (or0 < M) {
            ulong o0 = ulong(or0) * uint(N) + uint(oc);
            float4 v0 = float4(D[n][0], D[n][1], D[n][2], D[n][3]);
            if constexpr (INPLACE) v0 += float4(*reinterpret_cast<const device Vec4 *>(out + o0));
            else if (epilogue == 1u) v0 += float4(*reinterpret_cast<const device Vec4 *>(res + o0));
            *reinterpret_cast<device Vec4 *>(out + o0) = Vec4(v0);
        }
        if (or1 < M) {
            ulong o1 = ulong(or1) * uint(N) + uint(oc);
            float4 v1 = float4(D[n][4], D[n][5], D[n][6], D[n][7]);
            if constexpr (INPLACE) v1 += float4(*reinterpret_cast<const device Vec4 *>(out + o1));
            else if (epilogue == 1u) v1 += float4(*reinterpret_cast<const device Vec4 *>(res + o1));
            *reinterpret_cast<device Vec4 *>(out + o1) = Vec4(v1);
        }
    }
}

#define DEFINE_QMM_STAGED64_PAIR(SFX, T)                                                  \
kernel void dfm_m4_qmm_w4_nax_staged64_##SFX(                                             \
    const device T *x [[buffer(0)]],                                                      \
    const device uint *w [[buffer(1)]],                                                   \
    const device T *s [[buffer(2)]],                                                      \
    const device T *b [[buffer(3)]],                                                      \
    const device T *res [[buffer(4)]],                                                    \
    device T *out [[buffer(5)]],                                                          \
    constant QmmParams &p [[buffer(6)]],                                                  \
    uint2 tgid [[threadgroup_position_in_grid]],                                          \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    threadgroup T Ws[2 * 64 * 72];                                                        \
    dfm_qmm_w4_staged64_impl<T, false>(x, w, s, b, res, out, p, Ws, tgid, sid, lid);      \
}                                                                                         \
kernel void dfm_m4_qmm_w4_nax_staged64_##SFX##_inplace(                                   \
    const device T *x [[buffer(0)]],                                                      \
    const device uint *w [[buffer(1)]],                                                   \
    const device T *s [[buffer(2)]],                                                      \
    const device T *b [[buffer(3)]],                                                      \
    const device T *res [[buffer(4)]],                                                    \
    device T *out [[buffer(5)]],                                                          \
    constant QmmParams &p [[buffer(6)]],                                                  \
    uint2 tgid [[threadgroup_position_in_grid]],                                          \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    threadgroup T Ws[2 * 64 * 72];                                                        \
    dfm_qmm_w4_staged64_impl<T, true>(x, w, s, b, res, out, p, Ws, tgid, sid, lid);       \
}

DEFINE_QMM_STAGED64_PAIR(bf16, bfloat)
DEFINE_QMM_STAGED64_PAIR(f16,  half)

/* =========================================================================
 * Group B: Dense NAX matmul2d (NT & NN, 2D and batched 3D)
 * ========================================================================= */

template <typename T, int BM, int BN, bool TRANS_B, bool INPLACE>
static void dfm_gemm_nax_impl(
    const device T *A,
    const device T *B,
    const device T *res,
    device T *out,
    constant GemmParams &p,
    uint3 tgid,
    uint tid
) {
    uint M = p.M;
    uint N = p.N;
    uint K = p.K;
    uint batch = tgid.z;
    if (batch >= p.batch_count || M == 0u || N == 0u) return;
    uint tiles_m = (M + uint(BM) - 1u) / uint(BM);
    uint tiles_n = (N + uint(BN) - 1u) / uint(BN);
    if (tgid.x >= tiles_n || tgid.y >= tiles_m) return;
    uint tm = tgid.y;
    uint tn = tgid.x;
    if (tiles_m > 1u && tiles_n > 1u) {
        constexpr uint SWIZ = 8u;
        uint lin = tgid.y * tiles_n + tgid.x;
        uint chunk_size = tiles_m * SWIZ;
        uint chunk_id = lin / chunk_size;
        uint rem = lin % chunk_size;
        uint n_base = chunk_id * SWIZ;
        uint cur_swiz = min(SWIZ, tiles_n - n_base);
        tm = rem / cur_swiz;
        tn = n_base + (rem % cur_swiz);
    }
    uint m0 = tm * uint(BM);
    uint n0 = tn * uint(BN);
    if (m0 >= M || n0 >= N) return;

    const device T *Ab = A + ulong(batch) * p.a_batch_stride;
    const device T *Bb = B + ulong(batch) * p.b_batch_stride;
    device T *Ob = out + ulong(batch) * p.out_batch_stride;
    const device T *Rb = res + ulong(batch) * p.out_batch_stride;
    uint epilogue = INPLACE ? 2u : p.epilogue;

    if (K == 0u) {
        uint total = uint(BM) * uint(BN);
        for (uint idx = tid; idx < total; idx += 128u) {
            uint r = m0 + (idx / uint(BN));
            uint c = n0 + (idx % uint(BN));
            if (r < M && c < N) {
                ulong o_idx = ulong(r) * N + c;
                float v = 0.0f;
                if constexpr (INPLACE) v += float(Ob[o_idx]);
                else if (epilogue == 1u) v += float(Rb[o_idx]);
                Ob[o_idx] = T(v);
            }
        }
        return;
    }

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, int(dynamic_extent),
        false, TRANS_B, false,
        matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto A_dev = tensor<device T, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device T *>(Ab), dextents<int32_t, 2>{int32_t(K), int32_t(M)}
    );
    auto A_tile = A_dev.slice(0, int32_t(m0));

    auto B_dev = tensor<device T, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device T *>(Bb),
        TRANS_B ? dextents<int32_t, 2>{int32_t(K), int32_t(N)}
                : dextents<int32_t, 2>{int32_t(N), int32_t(K)}
    );
    auto B_tile = TRANS_B ? B_dev.slice(0, int32_t(n0)) : B_dev.slice(int32_t(n0), 0);

    auto c_coop = op.template get_destination_cooperative_tensor<decltype(A_tile), decltype(B_tile), float>();
    op.run(A_tile, B_tile, c_coop);

    for (uint i = 0u; i < c_coop.get_capacity(); ++i) {
        if (c_coop.is_valid_element(i)) {
            auto idx = c_coop.get_multidimensional_index(i);
            uint r = m0 + uint(idx[1]);
            uint c = n0 + uint(idx[0]);
            if (r < M && c < N) {
                ulong o_idx = ulong(r) * N + c;
                float v = c_coop[i];
                if constexpr (INPLACE) v += float(Ob[o_idx]);
                else if (epilogue == 1u) v += float(Rb[o_idx]);
                Ob[o_idx] = T(v);
            }
        }
    }
}

#define DEFINE_GEMM_PAIR(NAME, T, BM, BN, TB)                                             \
kernel void dfm_m4_gemm_##NAME(                                                           \
    const device T *A [[buffer(0)]],                                                      \
    const device T *B [[buffer(1)]],                                                      \
    const device T *res [[buffer(2)]],                                                    \
    device T *out [[buffer(3)]],                                                          \
    constant GemmParams &p [[buffer(4)]],                                                 \
    uint3 tgid [[threadgroup_position_in_grid]],                                          \
    uint tid [[thread_index_in_threadgroup]]                                              \
) {                                                                                       \
    dfm_gemm_nax_impl<T, BM, BN, TB, false>(A, B, res, out, p, tgid, tid);                \
}                                                                                         \
kernel void dfm_m4_gemm_##NAME##_inplace(                                                 \
    const device T *A [[buffer(0)]],                                                      \
    const device T *B [[buffer(1)]],                                                      \
    const device T *res [[buffer(2)]],                                                    \
    device T *out [[buffer(3)]],                                                          \
    constant GemmParams &p [[buffer(4)]],                                                 \
    uint3 tgid [[threadgroup_position_in_grid]],                                          \
    uint tid [[thread_index_in_threadgroup]]                                              \
) {                                                                                       \
    dfm_gemm_nax_impl<T, BM, BN, TB, true>(A, B, res, out, p, tgid, tid);                 \
}

DEFINE_GEMM_PAIR(nt_bf16, bfloat, 64, 64, true)
DEFINE_GEMM_PAIR(nn_bf16, bfloat, 64, 64, false)
DEFINE_GEMM_PAIR(nt_f16,  half,   64, 64, true)
DEFINE_GEMM_PAIR(nn_f16,  half,   64, 64, false)
DEFINE_GEMM_PAIR(nt_f32,  float,  32, 32, true)
DEFINE_GEMM_PAIR(nn_f32,  float,  32, 32, false)

/* =========================================================================
 * Group C: RMSNorm (1-barrier simd_sum register-cached + arbitrary fallback)
 * ========================================================================= */

template <typename T, bool INPLACE>
static void dfm_rms_norm_impl(
    const device T *in,
    const device T *gamma,
    device T *out,
    constant RmsNormParams &p,
    threadgroup float *sm_sq,
    uint row,
    uint tid,
    uint sid,
    uint lid
) {
    if (row >= p.rows) return;
    uint cols = p.cols;
    float eps = as_type<float>(p.eps_bits);
    float denom = as_type<float>(p.denom_bits);
    float g_shift = as_type<float>(p.gamma_shift_bits);
    bool has_gamma = (p.has_gamma != 0u);
    bool cbg = (p.cast_before_gamma != 0u);
    bool round_shift = (p.round_shift != 0u);

    ulong row_off = ulong(row) * cols;
    device T *y_row = out + row_off;

    /* Vectorized 1-pass register-cached path for cols <= 4096 (covers hidden=4096 in 1 read pass!) */
    constexpr ulong k_vec4_align_mask = ulong(alignof(vec<T, 4>)) - 1ul;
    if (cols <= 4096u && (cols & 3u) == 0u &&
        ((ulong(y_row) & k_vec4_align_mask) == 0ul) &&
        (INPLACE || ((ulong(in + row_off) & k_vec4_align_mask) == 0ul)) &&
        (!has_gamma || ((ulong(gamma) & k_vec4_align_mask) == 0ul))) {
        using Vec4 = vec<T, 4>;
        uint cols4 = cols >> 2;
        device Vec4 *y4 = reinterpret_cast<device Vec4 *>(y_row);
        const device Vec4 *x4 = INPLACE ? nullptr : reinterpret_cast<const device Vec4 *>(in + row_off);
        const device Vec4 *g4 = has_gamma ? reinterpret_cast<const device Vec4 *>(gamma) : nullptr;

        float4 regs4[4];
        float sq = 0.0f;
        uint count = 0u;
        for (uint c4 = tid; c4 < cols4; c4 += 256u) {
            float4 v = INPLACE ? float4(y4[c4]) : float4(x4[c4]);
            regs4[count++] = v;
            sq = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, sq))));
        }
        sq = simd_sum(sq);
        if (lid == 0u) sm_sq[sid] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = simd_sum((lid < 8u) ? sm_sq[lid] : 0.0f);
        float inv_rms = rsqrt(tot * (1.0f / denom) + eps);

        uint idx = 0u;
        for (uint c4 = tid; c4 < cols4; c4 += 256u) {
            float4 nv = regs4[idx++] * inv_rms;
            if (has_gamma) {
                if (cbg) nv = float4(Vec4(nv));
                float4 gv = float4(g4[c4]);
                if (g_shift != 0.0f) {
                    gv += g_shift;
                    if (round_shift) gv = float4(Vec4(gv));
                }
                nv *= gv;
            }
            y4[c4] = Vec4(nv);
        }
        return;
    }

    if (cols <= 2048u) {
        float regs[8];
        float sq = 0.0f;
        uint count = 0u;
        for (uint c = tid; c < cols; c += 256u) {
            float v = INPLACE ? float(y_row[c]) : float(in[row_off + c]);
            regs[count++] = v;
            sq = fma(v, v, sq);
        }
        sq = simd_sum(sq);
        if (lid == 0u) sm_sq[sid] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = simd_sum((lid < 8u) ? sm_sq[lid] : 0.0f);
        float inv_rms = rsqrt(tot * (1.0f / denom) + eps);

        uint idx = 0u;
        for (uint c = tid; c < cols; c += 256u) {
            float nv = regs[idx++] * inv_rms;
            if (has_gamma) {
                if (cbg) nv = float(T(nv));
                float g = float(gamma[c]);
                if (g_shift != 0.0f) {
                    g += g_shift;
                    if (round_shift) g = float(T(g));
                }
                nv *= g;
            }
            y_row[c] = T(nv);
        }
        return;
    }

    float sq = 0.0f;
    for (ulong c = ulong(tid); c < ulong(cols); c += 256ul) {
        float v = INPLACE ? float(y_row[c]) : float(in[row_off + c]);
        sq = fma(v, v, sq);
    }
    sq = simd_sum(sq);
    if (lid == 0u) sm_sq[sid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = simd_sum((lid < 8u) ? sm_sq[lid] : 0.0f);
    float inv_rms = rsqrt(tot * (1.0f / denom) + eps);

    for (ulong c = ulong(tid); c < ulong(cols); c += 256ul) {
        float nv = (INPLACE ? float(y_row[c]) : float(in[row_off + c])) * inv_rms;
        if (has_gamma) {
            if (cbg) nv = float(T(nv));
            float g = float(gamma[c]);
            if (g_shift != 0.0f) {
                g += g_shift;
                if (round_shift) g = float(T(g));
            }
            nv *= g;
        }
        y_row[c] = T(nv);
    }
}

#define DEFINE_RMS_NORM(SFX, T)                                                           \
kernel void dfm_m4_rms_norm_##SFX(                                                        \
    const device T *in [[buffer(0)]],                                                     \
    const device T *gamma [[buffer(1)]],                                                  \
    device T *out [[buffer(2)]],                                                          \
    constant RmsNormParams &p [[buffer(3)]],                                              \
    uint row [[threadgroup_position_in_grid]],                                            \
    uint tid [[thread_index_in_threadgroup]],                                             \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    threadgroup float sm_sq[8];                                                           \
    dfm_rms_norm_impl<T, false>(in, gamma, out, p, sm_sq, row, tid, sid, lid);            \
}                                                                                         \
kernel void dfm_m4_rms_norm_##SFX##_inplace(                                              \
    const device T *in [[buffer(0)]],                                                     \
    const device T *gamma [[buffer(1)]],                                                  \
    device T *out [[buffer(2)]],                                                          \
    constant RmsNormParams &p [[buffer(3)]],                                              \
    uint row [[threadgroup_position_in_grid]],                                            \
    uint tid [[thread_index_in_threadgroup]],                                             \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    threadgroup float sm_sq[8];                                                           \
    dfm_rms_norm_impl<T, true>(in, gamma, out, p, sm_sq, row, tid, sid, lid);             \
}

DEFINE_RMS_NORM(bf16, bfloat)
DEFINE_RMS_NORM(f16,  half)
DEFINE_RMS_NORM(f32,  float)

/* =========================================================================
 * Group D: Fused QKV-Post (Slice + QK-RMSNorm + RoPE + KV Cache Scatter)
 * ========================================================================= */

inline ulong dfm_qkv_in_base(uint row, ulong dim, uint slice_stride, uint slice_off, uint slice_heads) {
    if (slice_stride == 0u) {
        return ulong(row) * dim;
    }
    uint tok = row / slice_heads;
    uint hd = row - tok * slice_heads;
    return ulong(tok) * slice_stride + ulong(slice_off) + ulong(hd) * dim;
}

inline ulong dfm_rope_cs_base(uint row, uint S, uint H, uint sb, uint ss, uint sh) {
    ulong sh_prod = ulong(S) * ulong(H);
    ulong b = ulong(row) / sh_prod;
    ulong rem = ulong(row) - b * sh_prod;
    ulong s = rem / ulong(H);
    ulong h = rem - s * ulong(H);
    return b * ulong(sb) + s * ulong(ss) + h * ulong(sh);
}

template <typename T>
static void dfm_qkv_rope_row(
    const device T *in_buf,
    ulong in_base,
    const device T *cos_buf,
    const device T *sin_buf,
    ulong cbase,
    ulong sbase,
    device T *out_buf,
    ulong out_base,
    device T *extra_out,
    ulong extra_base,
    bool has_extra,
    const device T *gamma,
    bool has_norm,
    bool has_gamma,
    bool cbg,
    float eps,
    float inv_denom,
    uint half_d,
    bool cs_full,
    bool cos_last_unit,
    bool sin_last_unit,
    uint lid
) {
    float inv_rms = 1.0f;
    if (has_norm && half_d <= 128u) {
        float ra[4] = {0, 0, 0, 0};
        float rb[4] = {0, 0, 0, 0};
        float sq = 0.0f;
        uint it = 0u;
        for (uint c = lid; c < half_d; c += 32u) {
            float a = float(in_buf[in_base + c]);
            float b = float(in_buf[in_base + half_d + c]);
            ra[it] = a;
            rb[it] = b;
            it++;
            sq = fma(a, a, sq);
            sq = fma(b, b, sq);
        }
        inv_rms = rsqrt(simd_sum(sq) * inv_denom + eps);
        it = 0u;
        for (uint c = lid; c < half_d; c += 32u) {
            float n1 = ra[it] * inv_rms;
            float n2 = rb[it] * inv_rms;
            it++;
            if (has_gamma) {
                if (cbg) {
                    n1 = float(T(n1));
                    n2 = float(T(n2));
                }
                n1 *= float(gamma[c]);
                n2 *= float(gamma[half_d + c]);
            }
            float x1 = float(T(n1));
            float x2 = float(T(n2));
            float c1 = float(cos_buf[cos_last_unit ? cbase : (cbase + c)]);
            float s1 = float(sin_buf[sin_last_unit ? sbase : (sbase + c)]);
            float c2 = (cs_full && !cos_last_unit) ? float(cos_buf[cbase + half_d + c]) : c1;
            float s2 = (cs_full && !sin_last_unit) ? float(sin_buf[sbase + half_d + c]) : s1;
            T r1 = T(x1 * c1 - x2 * s1);
            T r2 = T(x2 * c2 + x1 * s2);
            out_buf[out_base + c] = r1;
            out_buf[out_base + half_d + c] = r2;
            if (has_extra) {
                extra_out[extra_base + c] = r1;
                extra_out[extra_base + half_d + c] = r2;
            }
        }
        return;
    }

    ulong half_d_u64 = ulong(half_d);
    if (has_norm) {
        float sq = 0.0f;
        for (ulong c = ulong(lid); c < half_d_u64; c += 32ul) {
            float a = float(in_buf[in_base + c]);
            float b = float(in_buf[in_base + half_d_u64 + c]);
            sq = fma(a, a, sq);
            sq = fma(b, b, sq);
        }
        inv_rms = rsqrt(simd_sum(sq) * inv_denom + eps);
    }

    for (ulong c = ulong(lid); c < half_d_u64; c += 32ul) {
        float x1 = float(in_buf[in_base + c]);
        float x2 = float(in_buf[in_base + half_d_u64 + c]);
        if (has_norm) {
            float n1 = x1 * inv_rms;
            float n2 = x2 * inv_rms;
            if (has_gamma) {
                if (cbg) {
                    n1 = float(T(n1));
                    n2 = float(T(n2));
                }
                n1 *= float(gamma[c]);
                n2 *= float(gamma[half_d_u64 + c]);
            }
            x1 = float(T(n1));
            x2 = float(T(n2));
        }
        float c1 = float(cos_buf[cos_last_unit ? cbase : (cbase + c)]);
        float s1 = float(sin_buf[sin_last_unit ? sbase : (sbase + c)]);
        float c2 = (cs_full && !cos_last_unit) ? float(cos_buf[cbase + half_d_u64 + c]) : c1;
        float s2 = (cs_full && !sin_last_unit) ? float(sin_buf[sbase + half_d_u64 + c]) : s1;
        T r1 = T(x1 * c1 - x2 * s1);
        T r2 = T(x2 * c2 + x1 * s2);
        out_buf[out_base + c] = r1;
        out_buf[out_base + half_d_u64 + c] = r2;
        if (has_extra) {
            extra_out[extra_base + c] = r1;
            extra_out[extra_base + half_d_u64 + c] = r2;
        }
    }
}

template <typename T>
static void dfm_qkv_post_impl(
    const device T *q_in,
    const device T *k_in,
    const device T *v_in,
    const device T *cos_buf,
    const device T *sin_buf,
    device T *q_out,
    device T *k_out,
    device T *v_out,
    const device T *q_gam,
    const device T *k_gam,
    device T *k_slice_out,
    device T *v_slice_out,
    const device uchar *dyn_start_buf,
    constant QkvPostParams &p,
    uint tgid_x,
    uint sid,
    uint lid
) {
    ulong row_u64 = ulong(tgid_x) * 4ul + ulong(sid);
    ulong q_rows_u64 = ulong(p.q_rows);
    ulong kv_rows_u64 = ulong(p.kv_rows);
    uint half_d = p.half_d;
    ulong dim = ulong(half_d) * 2ul;
    uint fl = p.flags;

    ulong tbase = p.static_tbase;
    if ((fl & (1u << 11)) != 0u) {
        long raw_s = ((fl & (1u << 12)) != 0u)
            ? long(*reinterpret_cast<const device int *>(dyn_start_buf))
            : *reinterpret_cast<const device long *>(dyn_start_buf);
        if (raw_s < 0) raw_s = 0;
        if (raw_s > long(p.dyn_max_start)) raw_s = long(p.dyn_max_start);
        tbase += ulong(raw_s) * p.dyn_stride;
    }

    bool cs_full = (fl & (1u << 6)) != 0u;
    bool cos_last_unit = (fl & (1u << 7)) != 0u;
    bool sin_last_unit = (fl & (1u << 8)) != 0u;

    if (row_u64 < q_rows_u64) {
        uint row = uint(row_u64);
        ulong in_base = dfm_qkv_in_base(row, dim, p.q_slice_stride, p.q_slice_off, p.q_slice_heads);
        ulong out_base = ulong(row) * dim;
        ulong cbase = dfm_rope_cs_base(row, p.S, p.H_q, p.cos_sb, p.cos_ss, p.cos_sh);
        ulong sbase = dfm_rope_cs_base(row, p.S, p.H_q, p.sin_sb, p.sin_ss, p.sin_sh);
        dfm_qkv_rope_row<T>(
            q_in, in_base, cos_buf, sin_buf, cbase, sbase,
            q_out, out_base, q_out, 0, false, q_gam,
            (fl & 1u) != 0u, (fl & 4u) != 0u, (fl & 16u) != 0u,
            as_type<float>(p.q_norm_eps_bits), as_type<float>(p.q_norm_inv_denom_bits),
            half_d, cs_full, cos_last_unit, sin_last_unit, lid
        );
    } else if (row_u64 < q_rows_u64 + kv_rows_u64) {
        uint krow = uint(row_u64 - q_rows_u64);
        ulong in_base = dfm_qkv_in_base(krow, dim, p.k_slice_stride, p.k_slice_off, p.k_slice_heads);
        ulong kbase = ulong(krow) * dim;
        uint k_s = (p.k_seq_dim > 0u) ? p.k_seq_dim : p.S;
        ulong cbase = dfm_rope_cs_base(krow, k_s, p.H_kv, p.cos_sb, p.cos_ss, p.cos_sh);
        ulong sbase = dfm_rope_cs_base(krow, k_s, p.H_kv, p.sin_sb, p.sin_ss, p.sin_sh);
        dfm_qkv_rope_row<T>(
            k_in, in_base, cos_buf, sin_buf, cbase, sbase,
            k_out, tbase + kbase, k_slice_out, kbase, (fl & (1u << 9)) != 0u, k_gam,
            (fl & 2u) != 0u, (fl & 8u) != 0u, (fl & 32u) != 0u,
            as_type<float>(p.k_norm_eps_bits), as_type<float>(p.k_norm_inv_denom_bits),
            half_d, cs_full, cos_last_unit, sin_last_unit, lid
        );
    } else if (row_u64 < q_rows_u64 + 2ul * kv_rows_u64) {
        uint vrow = uint(row_u64 - q_rows_u64 - kv_rows_u64);
        ulong in_base = dfm_qkv_in_base(vrow, dim, p.v_slice_stride, p.v_slice_off, p.v_slice_heads);
        ulong vbase = ulong(vrow) * dim;
        bool has_vsl = (fl & (1u << 10)) != 0u;
        for (ulong c = ulong(lid); c < dim; c += 32ul) {
            T vv = v_in[in_base + c];
            v_out[tbase + vbase + c] = vv;
            if (has_vsl) v_slice_out[vbase + c] = vv;
        }
    }
}

#define DEFINE_QKV_POST(SFX, T)                                                           \
kernel void dfm_m4_qkv_post_##SFX(                                                        \
    const device T *q_in [[buffer(0)]],                                                   \
    const device T *k_in [[buffer(1)]],                                                   \
    const device T *v_in [[buffer(2)]],                                                   \
    const device T *cos_b [[buffer(3)]],                                                  \
    const device T *sin_b [[buffer(4)]],                                                  \
    device T *q_out [[buffer(5)]],                                                        \
    device T *k_out [[buffer(6)]],                                                        \
    device T *v_out [[buffer(7)]],                                                        \
    const device T *q_gam [[buffer(8)]],                                                  \
    const device T *k_gam [[buffer(9)]],                                                  \
    device T *k_sl [[buffer(10)]],                                                        \
    device T *v_sl [[buffer(11)]],                                                        \
    const device uchar *dyn_s [[buffer(12)]],                                             \
    constant QkvPostParams &p [[buffer(13)]],                                             \
    uint tgid_x [[threadgroup_position_in_grid]],                                         \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    dfm_qkv_post_impl<T>(q_in, k_in, v_in, cos_b, sin_b, q_out, k_out, v_out,             \
                         q_gam, k_gam, k_sl, v_sl, dyn_s, p, tgid_x, sid, lid);           \
}

DEFINE_QKV_POST(bf16, bfloat)
DEFINE_QKV_POST(f16,  half)
DEFINE_QKV_POST(f32,  float)

/* =========================================================================
 * Group E: GQA FlashDecode Split & Combine (bf16/f16/f32, arbitrary D<=256)
 * ========================================================================= */

/* Overflow/underflow-safe F32 scaling by exp2(d_log2) across extreme score gaps with large V. */
inline float dfm_scale_exp2_f32(float x, float d_log2) {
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

/* Subnormal-safe convex blend a * wa + b * wb (prevents FTZ on near-FLT_MIN values like 2^-126). */
inline float dfm_convex_blend_f32(float a, float wa, float b, float wb) {
    float mv = max(abs(a), abs(b));
    if (mv > 0.0f && mv < 1.0e-20f) {
        return fma(a * 0x1p+64f, wa, (b * 0x1p+64f) * wb) * 0x1p-64f;
    }
    return fma(a, wa, b * wb);
}

inline float4 dfm_convex_blend_f32x4(float4 a, float wa, float4 b, float wb) {
    float4 m = max(abs(a), abs(b));
    float mv = max(max(m.x, m.y), max(m.z, m.w));
    if (mv > 0.0f && mv < 1.0e-20f) {
        return fma(a * 0x1p+64f, wa, (b * 0x1p+64f) * wb) * 0x1p-64f;
    }
    return fma(a, wa, b * wb);
}

template <typename T>
static void dfm_flash_decode_split_impl(
    const device T *Q,
    const device T *K,
    const device T *V,
    const device uchar *mask,
    device float *part_o,
    device float *part_ml,
    device T *out_direct,
    constant FlashDecodeParams &p,
    threadgroup int *sm_maxw,
    threadgroup float *sm_m,
    threadgroup float *sm_l,
    threadgroup float *sm_o,
    uint3 tgid,
    uint tid,
    uint sid,
    uint lid
) {
    /* Grid: x = B * H_kv * S_q (each TG handles 1 (b, sq, h_kv) across all G query heads), y = split_id */
    uint H_q = p.H_q;
    uint H_kv = p.H_kv;
    uint S_q = p.S_q;
    uint S_kv = p.S_kv;
    uint D = p.D;
    uint num_splits = p.num_splits;
    if (ulong(tgid.x) >= ulong(p.B) * ulong(H_kv) * ulong(S_q) || tgid.y >= num_splits) return;
    uint G = H_q / H_kv;
    float scale = as_type<float>(p.scale_bits);
    bool bshd = (p.flags & 1u) != 0u;
    bool has_mask = (p.flags & 2u) != 0u;
    bool mask_batched = (p.flags & 4u) != 0u;
    bool causal = (p.flags & 8u) != 0u;

    uint blk_id = tgid.x;
    uint split_id = tgid.y;
    uint sq = blk_id % S_q;
    uint bh_kv = blk_id / S_q;
    uint b = bh_kv / H_kv;
    uint hkv = bh_kv % H_kv;

    uint max_k = S_kv;
    if (causal) {
        long diag_shift = long(S_kv) - long(S_q);
        long lim = long(sq) + diag_shift + 1L;
        max_k = (lim <= 0L) ? 0u : ((ulong(lim) > ulong(S_kv)) ? S_kv : uint(lim));
    }

    ulong m_base = mask_batched ? (ulong(b) * S_kv) : 0ul;

    if (has_mask && max_k >= 64u) {
        ulong n_words = ulong(max_k) >> 3;
        int max_w = -1;
        const device ulong *mask64 = reinterpret_cast<const device ulong *>(mask + m_base);
        if ((m_base & 7ul) == 0ul && ((ulong(mask) & 7ul) == 0ul)) {
            for (ulong w = ulong(tid); w < n_words; w += 128ul) {
                if (mask64[w] != 0ul) max_w = int(w);
            }
            if (tid == 0u) {
                for (ulong kt = n_words << 3; kt < ulong(max_k); kt++) {
                    if (mask[m_base + kt] != 0) max_w = int(n_words);
                }
            }
        } else {
            for (ulong kt = ulong(tid); kt < ulong(max_k); kt += 128ul) {
                if (mask[m_base + kt] != 0) max_w = int(kt >> 3);
            }
        }
        max_w = simd_max(max_w);
        if (lid == 0u) sm_maxw[sid] = max_w;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int blk_max_w = -1;
        for (uint w = 0u; w < 4u; w++) blk_max_w = max(blk_max_w, sm_maxw[w]);
        if (blk_max_w < 0) {
            max_k = 0u;
        } else {
            ulong eff_k = ulong(blk_max_w + 1) << 3;
            if (eff_k < ulong(max_k)) max_k = uint(eff_k);
        }
    }

    uint k_start = (num_splits == 1u) ? 0u : uint((ulong(split_id) * max_k) / num_splits);
    uint k_end = (num_splits == 1u) ? max_k : uint((ulong(split_id + 1u) * max_k) / num_splits);

    if (k_start >= k_end) {
        if (num_splits == 1u) {
            for (ulong g = sid; g < ulong(G); g += 4ul) {
                ulong hq = ulong(hkv) * ulong(G) + g;
                ulong o_base = bshd ? (((ulong(b) * S_q + sq) * H_q + hq) * D)
                                    : (((ulong(b) * H_q + hq) * S_q + sq) * D);
                for (uint d = lid; d < D; d += 32u) {
                    out_direct[o_base + d] = T(NAN);
                }
            }
        } else {
            for (ulong g = sid; g < ulong(G); g += 4ul) {
                ulong hq = ulong(hkv) * ulong(G) + g;
                ulong row_id = (ulong(b) * H_q + hq) * S_q + sq;
                ulong slot = row_id * num_splits + split_id;
                if (lid == 0u) {
                    part_ml[slot * 2ul] = -INFINITY;
                    part_ml[slot * 2ul + 1ul] = 0.0f;
                }
                for (uint d = lid; d < D; d += 32u) {
                    part_o[slot * D + d] = 0.0f;
                }
            }
        }
        return;
    }

    ulong kv_stride = bshd ? (ulong(H_kv) * D) : ulong(D);
    ulong kv_base = bshd ? ((ulong(b) * S_kv * H_kv + hkv) * D)
                         : ((ulong(b) * H_kv + hkv) * S_kv * D);

    /* Fast simultaneous GQA pass for bf16/f16, G <= 4, D == 128: reads K & V ONCE for all G heads! */
    if constexpr (!is_same_v<T, float>) {
        if (G <= 4u && D == 128u &&
            ((ulong(Q) & 7ul) == 0ul) && ((ulong(K) & 7ul) == 0ul) &&
            ((ulong(V) & 7ul) == 0ul) &&
            ((num_splits == 1u) ? ((ulong(out_direct) & 7ul) == 0ul)
                                : ((ulong(part_o) & 15ul) == 0ul))) {
            using Vec4 = vec<T, 4>;
            float4 q_r[4];
            float m_v[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
            float l_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float4 acc_r[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
            /* Exact power-of-2 pre-scale (via ldexp) keeps |acc_r| < FLT_MAX for bf16 V up to BF16_MAX. */
            uint k_iters = (k_end > k_start) ? (((k_end - k_start - 1u) >> 2) + 1u) : 1u;
            float v_scale = ldexp(1.0f, -int(32u - clz(k_iters)));

            for (uint g = 0u; g < G; g++) {
                uint hq = hkv * G + g;
                ulong q_off = bshd ? (((ulong(b) * S_q + sq) * H_q + hq) * 128ul)
                                   : (((ulong(b) * H_q + hq) * S_q + sq) * 128ul);
                q_r[g] = float4(*reinterpret_cast<const device Vec4 *>(Q + q_off + lid * 4u));
            }

            /* 32-bit non-wrapping trip count (n_it <= 2^30 even when S_kv == UINT32_MAX). */
            uint n_it = (ulong(k_end) > ulong(k_start) + ulong(sid))
                ? uint(((ulong(k_end) - 1ul - (ulong(k_start) + ulong(sid))) >> 2) + 1ul)
                : 0u;
            for (uint it = 0u; it < n_it; it++) {
                uint k_idx = k_start + sid + (it << 2);
                if (has_mask && mask[m_base + ulong(k_idx)] == 0) continue;
                ulong kv_off = kv_base + ulong(k_idx) * kv_stride + lid * 4u;
                float4 kv = float4(*reinterpret_cast<const device Vec4 *>(K + kv_off));
                float4 vv = float4(*reinterpret_cast<const device Vec4 *>(V + kv_off));
                if constexpr (is_same_v<T, bfloat>) {
                    vv *= v_scale;
                }

                for (uint g = 0u; g < G; g++) {
                    float d4 = dot(q_r[g], kv);
                    float score = simd_sum(d4) * scale;
                    if (isnan(score)) {
                        m_v[g] = NAN;
                        l_v[g] = NAN;
                        acc_r[g] = float4(NAN);
                    } else if (score != -INFINITY && !isnan(l_v[g])) {
                        float m_new = (l_v[g] == 0.0f) ? score : max(m_v[g], score);
                        float alpha = (l_v[g] > 0.0f) ? exp2((m_v[g] - m_new) * DFM_LOG2E) : 0.0f;
                        float p_w = exp2((score - m_new) * DFM_LOG2E);
                        acc_r[g] = fma(acc_r[g], alpha, vv * p_w);
                        m_v[g] = m_new;
                        l_v[g] = l_v[g] * alpha + p_w;
                    }
                }
            }

            for (uint g = 0u; g < G; g++) {
                if constexpr (is_same_v<T, bfloat>) {
                    float lv = l_v[g];
                    if (lv > 0.0f && isfinite(lv)) {
                        acc_r[g] *= (1.0f / (lv * v_scale));
                    }
                }
                if (lid == 0u) {
                    sm_m[sid * 4u + g] = m_v[g];
                    sm_l[sid * 4u + g] = l_v[g];
                }
                *reinterpret_cast<threadgroup float4 *>(sm_o + (sid * 4u + g) * 128u + lid * 4u) = acc_r[g];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            /* All 4 simdgroups reduce in parallel (1 single barrier): sid handles head g = sid. */
            if (sid < G) {
                uint g = sid;
                uint hq = hkv * G + g;
                bool has_gm = false;
                float gm = -INFINITY;
                bool any_nan = false;
                for (uint w = 0u; w < 4u; w++) {
                    float lw = sm_l[w * 4u + g];
                    float mw = sm_m[w * 4u + g];
                    if (isnan(lw) || isnan(mw)) {
                        any_nan = true;
                    } else if (lw > 0.0f) {
                        gm = has_gm ? max(gm, mw) : mw;
                        has_gm = true;
                    }
                }
                float gl = any_nan ? NAN : 0.0f;
                float4 out4 = any_nan ? float4(NAN) : float4(0.0f);
                if (any_nan) {
                    gm = NAN;
                } else if (has_gm) {
                    if constexpr (is_same_v<T, bfloat>) {
                        float ws[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        for (uint w = 0u; w < 4u; w++) {
                            float lw = sm_l[w * 4u + g];
                            if (lw > 0.0f) {
                                float wsc = lw * exp2((sm_m[w * 4u + g] - gm) * DFM_LOG2E);
                                ws[w] = wsc;
                                gl += wsc;
                            }
                        }
                        if (gl > 0.0f && isfinite(gl)) {
                            float inv_gl = 1.0f / gl;
                            for (uint w = 0u; w < 4u; w++) {
                                if (ws[w] > 0.0f) {
                                    float4 ow = *reinterpret_cast<threadgroup float4 *>(
                                        sm_o + (w * 4u + g) * 128u + lid * 4u
                                    );
                                    out4 = fma(ow, ws[w] * inv_gl, out4);
                                }
                            }
                        }
                    } else {
                        for (uint w = 0u; w < 4u; w++) {
                            float lw = sm_l[w * 4u + g];
                            if (lw > 0.0f) {
                                float sc = exp2((sm_m[w * 4u + g] - gm) * DFM_LOG2E);
                                gl += lw * sc;
                                float4 ow = *reinterpret_cast<threadgroup float4 *>(
                                    sm_o + (w * 4u + g) * 128u + lid * 4u
                                );
                                out4 = fma(ow, sc, out4);
                            }
                        }
                    }
                }

                if (num_splits == 1u) {
                    ulong o_base = bshd ? (((ulong(b) * S_q + sq) * H_q + hq) * 128ul)
                                        : (((ulong(b) * H_q + hq) * S_q + sq) * 128ul);
                    bool ok = has_gm && !any_nan && gl > 0.0f && isfinite(gl);
                    float4 fv = is_same_v<T, bfloat>
                        ? (ok ? out4 : float4(NAN))
                        : (ok ? (out4 * (1.0f / gl)) : float4(NAN));
                    *reinterpret_cast<device Vec4 *>(out_direct + o_base + lid * 4u) = Vec4(fv);
                } else {
                    ulong row_id = (ulong(b) * H_q + hq) * S_q + sq;
                    ulong slot = row_id * num_splits + split_id;
                    if (lid == 0u) {
                        part_ml[slot * 2ul] = gm;
                        part_ml[slot * 2ul + 1ul] = gl;
                    }
                    *reinterpret_cast<device float4 *>(part_o + slot * 128ul + lid * 4u) = out4;
                }
            }
            return;
        }
    }

    /* Up to 8 dims per lane (supports arbitrary D <= 256) */
    uint d_iters = (D + 31u) >> 5; /* 2 for D=64, 4 for D=128 */

    for (uint g = 0u; g < G; g++) {
        uint hq = hkv * G + g;
        ulong q_off = bshd ? (((ulong(b) * S_q + sq) * H_q + hq) * D)
                           : (((ulong(b) * H_q + hq) * S_q + sq) * D);

        float q_reg[8];
        for (uint it = 0u; it < d_iters; it++) {
            uint d = lid + it * 32u;
            q_reg[it] = (d < D) ? float(Q[q_off + d]) : 0.0f;
        }

        float m_val = -INFINITY;
        float l_val = 0.0f;
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

        for (ulong k_idx = ulong(k_start) + ulong(sid); k_idx < ulong(k_end); k_idx += 4ul) {
            if (has_mask && mask[m_base + k_idx] == 0) continue;

            ulong kv_off = kv_base + k_idx * kv_stride;
            float dot = 0.0f;
            for (uint it = 0u; it < d_iters; it++) {
                uint d = lid + it * 32u;
                if (d < D) {
                    dot = fma(q_reg[it], float(K[kv_off + d]), dot);
                }
            }
            float score = simd_sum(dot) * scale;
            if (isnan(score)) {
                m_val = NAN;
                l_val = NAN;
                for (uint it = 0u; it < d_iters; it++) acc[it] = NAN;
            } else if (score != -INFINITY && !isnan(l_val)) {
                float m_new = (l_val == 0.0f) ? score : max(m_val, score);
                float d_a = (l_val > 0.0f) ? ((m_val - m_new) * DFM_LOG2E) : -INFINITY;
                float d_p = (score - m_new) * DFM_LOG2E;
                float alpha = (l_val > 0.0f) ? exp2(d_a) : 0.0f;
                float p_w = exp2(d_p);
                float l_old = l_val * alpha;
                float l_new = l_old + p_w;
                if constexpr (is_same_v<T, float>) {
                    if (l_val > 0.0f && d_a <= -120.0f) {
                        float a_log2 = d_a + log2(l_val / l_new);
                        for (uint it = 0u; it < d_iters; it++) {
                            uint d = lid + it * 32u;
                            float vv = (d < D) ? float(V[kv_off + d]) : 0.0f;
                            acc[it] = vv + dfm_scale_exp2_f32(acc[it], a_log2);
                        }
                    } else if (d_p <= -120.0f) {
                        float p_log2 = d_p - log2(l_new);
                        for (uint it = 0u; it < d_iters; it++) {
                            uint d = lid + it * 32u;
                            float vv = (d < D) ? float(V[kv_off + d]) : 0.0f;
                            acc[it] += dfm_scale_exp2_f32(vv, p_log2);
                        }
                    } else {
                        float w_old, w_new;
                        if (p_w <= l_old) {
                            w_new = p_w / l_new;
                            w_old = 1.0f - w_new;
                        } else {
                            w_old = l_old / l_new;
                            w_new = 1.0f - w_old;
                        }
                        for (uint it = 0u; it < d_iters; it++) {
                            uint d = lid + it * 32u;
                            float vv = (d < D) ? float(V[kv_off + d]) : 0.0f;
                            acc[it] = fma(acc[it], w_old, vv * w_new);
                        }
                    }
                } else if constexpr (is_same_v<T, bfloat>) {
                    float w_old, w_new;
                    if (p_w <= l_old) {
                        w_new = p_w / l_new;
                        w_old = 1.0f - w_new;
                    } else {
                        w_old = l_old / l_new;
                        w_new = 1.0f - w_old;
                    }
                    for (uint it = 0u; it < d_iters; it++) {
                        uint d = lid + it * 32u;
                        float vv = (d < D) ? float(V[kv_off + d]) : 0.0f;
                        acc[it] = fma(acc[it], w_old, vv * w_new);
                    }
                } else {
                    for (uint it = 0u; it < d_iters; it++) {
                        uint d = lid + it * 32u;
                        float vv = (d < D) ? float(V[kv_off + d]) : 0.0f;
                        acc[it] = fma(acc[it], alpha, vv * p_w);
                    }
                }
                m_val = m_new;
                l_val = l_new;
            }
        }

        if (lid == 0u) {
            sm_m[sid] = m_val;
            sm_l[sid] = l_val;
        }
        for (uint it = 0u; it < d_iters; it++) {
            uint d = lid + it * 32u;
            if (d < D) sm_o[sid * 256u + d] = acc[it];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sid == 0u) {
            bool has_gm = false;
            float gm = -INFINITY;
            bool any_nan = false;
            for (uint w = 0u; w < 4u; w++) {
                float lw = sm_l[w];
                if (isnan(lw) || isnan(sm_m[w])) {
                    any_nan = true;
                } else if (lw > 0.0f) {
                    gm = has_gm ? max(gm, sm_m[w]) : sm_m[w];
                    has_gm = true;
                }
            }

            float gl = any_nan ? NAN : 0.0f;
            float out_r[8] = {0, 0, 0, 0, 0, 0, 0, 0};

            if (any_nan) {
                gm = NAN;
                for (uint it = 0u; it < d_iters; it++) out_r[it] = NAN;
            } else if (has_gm) {
                if constexpr (is_same_v<T, float>) {
                    float gl_sum = 0.0f;
                    for (uint w = 0u; w < 4u; w++) {
                        float lw = sm_l[w];
                        if (lw > 0.0f) {
                            gl_sum += lw * exp2((sm_m[w] - gm) * DFM_LOG2E);
                        }
                    }
                    bool has_g = false;
                    float acc_l = 0.0f;
                    bool has_underflow = false;
                    float uf_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                    for (uint w = 0u; w < 4u; w++) {
                        float lw = sm_l[w];
                        if (lw > 0.0f) {
                            float d_w = (sm_m[w] - gm) * DFM_LOG2E;
                            float l_cur = lw * exp2(d_w);
                            if (l_cur == 0.0f) {
                                has_underflow = true;
                                float eff_log2 = (gl_sum > 0.0f && isfinite(gl_sum))
                                    ? (d_w + log2(lw / gl_sum))
                                    : d_w;
                                for (uint it = 0u; it < d_iters; it++) {
                                    uint d = lid + it * 32u;
                                    if (d < D) {
                                        float ow = sm_o[w * 256u + d];
                                        uf_acc[it] += isfinite(ow)
                                            ? dfm_scale_exp2_f32(ow, eff_log2)
                                            : (ow * 0.0f);
                                    }
                                }
                            } else if (!has_g) {
                                acc_l = l_cur;
                                has_g = true;
                                for (uint it = 0u; it < d_iters; it++) {
                                    uint d = lid + it * 32u;
                                    if (d < D) out_r[it] = sm_o[w * 256u + d];
                                }
                            } else {
                                float l_new = acc_l + l_cur;
                                float wa, wb;
                                if (l_cur <= acc_l) {
                                    wb = l_cur / l_new;
                                    wa = 1.0f - wb;
                                } else {
                                    wa = acc_l / l_new;
                                    wb = 1.0f - wa;
                                }
                                for (uint it = 0u; it < d_iters; it++) {
                                    uint d = lid + it * 32u;
                                    if (d < D) out_r[it] = dfm_convex_blend_f32(out_r[it], wa, sm_o[w * 256u + d], wb);
                                }
                                acc_l = l_new;
                            }
                        }
                    }
                    if (has_underflow) {
                        for (uint it = 0u; it < d_iters; it++) {
                            out_r[it] += uf_acc[it];
                        }
                    }
                    gl = acc_l;
                } else if constexpr (is_same_v<T, bfloat>) {
                    float acc_m = -INFINITY;
                    float acc_l = 0.0f;
                    for (uint w = 0u; w < 4u; w++) {
                        float lw = sm_l[w];
                        if (lw > 0.0f) {
                            float mw = sm_m[w];
                            if (acc_l == 0.0f) {
                                acc_m = mw;
                                acc_l = lw;
                                for (uint it = 0u; it < d_iters; it++) {
                                    uint d = lid + it * 32u;
                                    if (d < D) out_r[it] = sm_o[w * 256u + d];
                                }
                            } else {
                                float m_new = max(acc_m, mw);
                                float d_a = (acc_m - m_new) * DFM_LOG2E;
                                float d_b = (mw - m_new) * DFM_LOG2E;
                                float a_s = acc_l * exp2(d_a);
                                float b_s = lw * exp2(d_b);
                                float l_new = a_s + b_s;
                                if (l_new > 0.0f) {
                                    float wa, wb;
                                    if (b_s <= a_s) {
                                        wb = b_s / l_new;
                                        wa = 1.0f - wb;
                                    } else {
                                        wa = a_s / l_new;
                                        wb = 1.0f - wa;
                                    }
                                    for (uint it = 0u; it < d_iters; it++) {
                                        uint d = lid + it * 32u;
                                        if (d < D) out_r[it] = dfm_convex_blend_f32(out_r[it], wa, sm_o[w * 256u + d], wb);
                                    }
                                }
                                acc_m = m_new;
                                acc_l = l_new;
                            }
                        }
                    }
                    gm = acc_m;
                    gl = acc_l;
                } else {
                    for (uint w = 0u; w < 4u; w++) {
                        float lw = sm_l[w];
                        if (lw > 0.0f) {
                            float sc = exp2((sm_m[w] - gm) * DFM_LOG2E);
                            gl += lw * sc;
                            for (uint it = 0u; it < d_iters; it++) {
                                uint d = lid + it * 32u;
                                if (d < D) out_r[it] = fma(sm_o[w * 256u + d], sc, out_r[it]);
                            }
                        }
                    }
                }
            }

            if (num_splits == 1u) {
                ulong o_base = q_off;
                if constexpr (is_same_v<T, float> || is_same_v<T, bfloat>) {
                    bool ok = has_gm && !any_nan && gl > 0.0f && isfinite(gl);
                    for (uint it = 0u; it < d_iters; it++) {
                        uint d = lid + it * 32u;
                        if (d < D) out_direct[o_base + d] = T(ok ? out_r[it] : NAN);
                    }
                } else {
                    bool ok = has_gm && !any_nan && gl > 0.0f && isfinite(gl);
                    float inv_gl = ok ? (1.0f / gl) : NAN;
                    for (uint it = 0u; it < d_iters; it++) {
                        uint d = lid + it * 32u;
                        if (d < D) out_direct[o_base + d] = T(ok ? (out_r[it] * inv_gl) : NAN);
                    }
                }
            } else {
                ulong row_id = (ulong(b) * H_q + hq) * S_q + sq;
                ulong slot = row_id * num_splits + split_id;
                if (lid == 0u) {
                    part_ml[slot * 2ul] = gm;
                    part_ml[slot * 2ul + 1ul] = gl;
                }
                for (uint it = 0u; it < d_iters; it++) {
                    uint d = lid + it * 32u;
                    if (d < D) part_o[slot * D + d] = out_r[it];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template <typename T>
static void dfm_flash_decode_combine_impl(
    const device float *part_o,
    const device float *part_ml,
    device T *out,
    constant FlashDecodeParams &p,
    uint row_id,
    uint tid
) {
    uint H_q = p.H_q;
    uint S_q = p.S_q;
    uint D = p.D;
    uint num_splits = p.num_splits;
    bool bshd = (p.flags & 1u) != 0u;

    ulong total_rows = ulong(p.B) * H_q * S_q;
    if (ulong(row_id) >= total_rows) return;

    ulong out_base;
    if (bshd) {
        uint sq = row_id % S_q;
        uint bh = row_id / S_q;
        uint b = bh / H_q;
        uint hq = bh % H_q;
        out_base = ((ulong(b) * S_q + sq) * H_q + hq) * D;
    } else {
        out_base = ulong(row_id) * D;
    }

    ulong base_slot = ulong(row_id) * num_splits;

    /* Fast 1-simdgroup Vec4 combine for bf16/f16, D == 128, num_splits <= 32 (zero redundant exp2). */
    if constexpr (!is_same_v<T, float>) {
        if (D == 128u && num_splits <= 32u &&
            ((ulong(out) & 7ul) == 0ul) && ((ulong(part_o) & 15ul) == 0ul)) {
            if (tid >= 32u) return;
            using Vec4 = vec<T, 4>;
            float sm = (tid < num_splits) ? part_ml[(base_slot + tid) * 2ul] : -INFINITY;
            float sl = (tid < num_splits) ? part_ml[(base_slot + tid) * 2ul + 1ul] : 0.0f;
            bool my_nan = (tid < num_splits) && (isnan(sl) || (sl > 0.0f && isnan(sm)));
            bool any_nan = simd_any(my_nan);
            bool my_valid = (tid < num_splits) && !isnan(sl) && (sl > 0.0f) && !isnan(sm);
            bool has_gm = simd_any(my_valid);
            if (any_nan || !has_gm) {
                *reinterpret_cast<device Vec4 *>(out + out_base + tid * 4u) = Vec4(float4(NAN));
                return;
            }
            if constexpr (is_same_v<T, bfloat>) {
                float acc_m = -INFINITY;
                float acc_l = 0.0f;
                float4 acc = float4(0.0f);
                for (uint s = 0u; s < num_splits; s++) {
                    float sm_s = simd_shuffle(sm, s);
                    float sl_s = simd_shuffle(sl, s);
                    if (!isnan(sl_s) && sl_s > 0.0f && !isnan(sm_s)) {
                        float4 ov = *reinterpret_cast<const device float4 *>(
                            part_o + (base_slot + s) * 128ul + tid * 4u
                        );
                        if (acc_l == 0.0f) {
                            acc_m = sm_s;
                            acc_l = sl_s;
                            acc = ov;
                        } else {
                            float m_new = max(acc_m, sm_s);
                            float a_s = acc_l * exp2((acc_m - m_new) * DFM_LOG2E);
                            float b_s = sl_s * exp2((sm_s - m_new) * DFM_LOG2E);
                            float l_new = a_s + b_s;
                            if (l_new > 0.0f) {
                                float wa, wb;
                                if (b_s <= a_s) {
                                    wb = b_s / l_new;
                                    wa = 1.0f - wb;
                                } else {
                                    wa = a_s / l_new;
                                    wb = 1.0f - wa;
                                }
                                acc = dfm_convex_blend_f32x4(acc, wa, ov, wb);
                            }
                            acc_m = m_new;
                            acc_l = l_new;
                        }
                    }
                }
                bool ok = (acc_l > 0.0f && isfinite(acc_l));
                *reinterpret_cast<device Vec4 *>(out + out_base + tid * 4u) = Vec4(ok ? acc : float4(NAN));
                return;
            }
            float gm = simd_max(my_valid ? sm : -INFINITY);
            float sc = my_valid ? exp2((sm - gm) * DFM_LOG2E) : 0.0f;
            float gl = simd_sum(my_valid ? (sl * sc) : 0.0f);
            if (!(gl > 0.0f && isfinite(gl))) {
                *reinterpret_cast<device Vec4 *>(out + out_base + tid * 4u) = Vec4(float4(NAN));
                return;
            }
            float4 acc = float4(0.0f);
            for (uint s = 0u; s < num_splits; s++) {
                float w = simd_shuffle(sc, s);
                if (w > 0.0f) {
                    acc = fma(
                        *reinterpret_cast<const device float4 *>(part_o + (base_slot + s) * 128ul + tid * 4u),
                        w,
                        acc
                    );
                }
            }
            *reinterpret_cast<device Vec4 *>(out + out_base + tid * 4u) = Vec4(acc * (1.0f / gl));
            return;
        }
    }

    for (uint d = tid; d < D; d += 128u) {
        bool has_gm = false;
        bool any_nan = false;
        float gm = -INFINITY;
        for (uint s = 0u; s < num_splits; s++) {
            float sl = part_ml[(base_slot + s) * 2ul + 1ul];
            float sm = part_ml[(base_slot + s) * 2ul];
            if (isnan(sl) || (sl > 0.0f && isnan(sm))) {
                any_nan = true;
            } else if (sl > 0.0f) {
                gm = has_gm ? max(gm, sm) : sm;
                has_gm = true;
            }
        }

        if (any_nan || !has_gm) {
            out[out_base + d] = T(NAN);
            continue;
        }

        float gl = 0.0f;
        float acc = 0.0f;
        if constexpr (is_same_v<T, float>) {
            float gl_sum = 0.0f;
            for (uint s = 0u; s < num_splits; s++) {
                float sl = part_ml[(base_slot + s) * 2ul + 1ul];
                if (sl > 0.0f) {
                    gl_sum += sl * exp2((part_ml[(base_slot + s) * 2ul] - gm) * DFM_LOG2E);
                }
            }
            bool has_g = false;
            float acc_l = 0.0f;
            bool has_underflow = false;
            float uf_acc = 0.0f;
            for (uint s = 0u; s < num_splits; s++) {
                float sl = part_ml[(base_slot + s) * 2ul + 1ul];
                if (sl > 0.0f) {
                    float sm = part_ml[(base_slot + s) * 2ul];
                    float ov = part_o[(base_slot + s) * D + d];
                    float d_s = (sm - gm) * DFM_LOG2E;
                    float l_cur = sl * exp2(d_s);
                    if (l_cur == 0.0f) {
                        has_underflow = true;
                        float eff_log2 = (gl_sum > 0.0f && isfinite(gl_sum))
                            ? (d_s + log2(sl / gl_sum))
                            : d_s;
                        uf_acc += isfinite(ov) ? dfm_scale_exp2_f32(ov, eff_log2) : (ov * 0.0f);
                    } else if (!has_g) {
                        acc_l = l_cur;
                        acc = ov;
                        has_g = true;
                    } else {
                        float l_new = acc_l + l_cur;
                        float wa, wb;
                        if (l_cur <= acc_l) {
                            wb = l_cur / l_new;
                            wa = 1.0f - wb;
                        } else {
                            wa = acc_l / l_new;
                            wb = 1.0f - wa;
                        }
                        acc = dfm_convex_blend_f32(acc, wa, ov, wb);
                        acc_l = l_new;
                    }
                }
            }
            if (has_underflow) acc += uf_acc;
            out[out_base + d] = T((acc_l > 0.0f && isfinite(acc_l)) ? acc : NAN);
        } else if constexpr (is_same_v<T, bfloat>) {
            float acc_m = -INFINITY;
            float acc_l = 0.0f;
            for (uint s = 0u; s < num_splits; s++) {
                float sl = part_ml[(base_slot + s) * 2ul + 1ul];
                if (sl > 0.0f) {
                    float sm = part_ml[(base_slot + s) * 2ul];
                    float ov = part_o[(base_slot + s) * D + d];
                    if (acc_l == 0.0f) {
                        acc_m = sm;
                        acc_l = sl;
                        acc = ov;
                    } else {
                        float m_new = max(acc_m, sm);
                        float d_a = (acc_m - m_new) * DFM_LOG2E;
                        float d_b = (sm - m_new) * DFM_LOG2E;
                        float a_s = acc_l * exp2(d_a);
                        float b_s = sl * exp2(d_b);
                        float l_new = a_s + b_s;
                        if (l_new > 0.0f) {
                            float wa, wb;
                            if (b_s <= a_s) {
                                wb = b_s / l_new;
                                wa = 1.0f - wb;
                            } else {
                                wa = a_s / l_new;
                                wb = 1.0f - wa;
                            }
                            acc = dfm_convex_blend_f32(acc, wa, ov, wb);
                        }
                        acc_m = m_new;
                        acc_l = l_new;
                    }
                }
            }
            out[out_base + d] = T((acc_l > 0.0f && isfinite(acc_l)) ? acc : NAN);
        } else {
            for (uint s = 0u; s < num_splits; s++) {
                float sl = part_ml[(base_slot + s) * 2ul + 1ul];
                if (sl > 0.0f) {
                    float sc = exp2((part_ml[(base_slot + s) * 2ul] - gm) * DFM_LOG2E);
                    gl += sl * sc;
                    acc = fma(part_o[(base_slot + s) * D + d], sc, acc);
                }
            }
            out[out_base + d] = T((gl > 0.0f && isfinite(gl)) ? (acc / gl) : NAN);
        }
    }
}

#define DEFINE_FLASH_DECODE(SFX, T)                                                       \
kernel void dfm_m4_flash_decode_split_##SFX(                                              \
    const device T *Q [[buffer(0)]],                                                      \
    const device T *K [[buffer(1)]],                                                      \
    const device T *V [[buffer(2)]],                                                      \
    const device uchar *mask [[buffer(3)]],                                               \
    device float *part_o [[buffer(4)]],                                                   \
    device float *part_ml [[buffer(5)]],                                                  \
    device T *out_d [[buffer(6)]],                                                        \
    constant FlashDecodeParams &p [[buffer(7)]],                                          \
    uint3 tgid [[threadgroup_position_in_grid]],                                          \
    uint tid [[thread_index_in_threadgroup]],                                             \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    threadgroup int sm_maxw[4];                                                           \
    threadgroup float sm_m[16];                                                           \
    threadgroup float sm_l[16];                                                           \
    threadgroup float sm_o[16 * 128];                                                     \
    dfm_flash_decode_split_impl<T>(Q, K, V, mask, part_o, part_ml, out_d, p,              \
                                   sm_maxw, sm_m, sm_l, sm_o, tgid, tid, sid, lid);       \
}                                                                                         \
kernel void dfm_m4_flash_decode_combine_##SFX(                                            \
    const device float *part_o [[buffer(0)]],                                             \
    const device float *part_ml [[buffer(1)]],                                            \
    device T *out [[buffer(2)]],                                                          \
    constant FlashDecodeParams &p [[buffer(3)]],                                          \
    uint row_id [[threadgroup_position_in_grid]],                                         \
    uint tid [[thread_index_in_threadgroup]]                                              \
) {                                                                                       \
    dfm_flash_decode_combine_impl<T>(part_o, part_ml, out, p, row_id, tid);               \
}

DEFINE_FLASH_DECODE(bf16, bfloat)
DEFINE_FLASH_DECODE(f16,  half)
DEFINE_FLASH_DECODE(f32,  float)

/* =========================================================================
 * Group F: Metal 4 NAX FlashAttention Prefill (D=64 & D=128, bf16/f16/f32)
 * ========================================================================= */

template <int D, int BM, int BN, int TPB>
static void dfm_flash_prefill_nax_f32_impl(
    const device float *Q,
    const device float *K,
    const device float *V,
    const device uchar *mask,
    device float *O,
    constant FlashPrefillParams &p,
    threadgroup float *smem_s,
    threadgroup float *smem_alpha,
    threadgroup float *smem_alog2,
    threadgroup float *smem_mnew,
    threadgroup float *smem_lnew,
    uint2 tgid,
    uint sid,
    uint lid
) {
    constexpr int S_STRIDE = BN + 4;
    constexpr int P_STRIDE = BN + 8;
    constexpr int SG_S_FLOATS = 16 * S_STRIDE;
    constexpr int SG_P_FLOATS = 16 * P_STRIDE;
    constexpr int SG_SLICE_FLOATS = (SG_S_FLOATS > SG_P_FLOATS) ? SG_S_FLOATS : SG_P_FLOATS;

    uint B = p.B;
    uint H_q = p.H_q;
    uint H_kv = p.H_kv;
    uint S_q = p.S_q;
    uint S_kv = p.S_kv;
    if (S_q == 0u || ulong(tgid.y) >= ulong(B) * ulong(H_q)) return;
    float scale = as_type<float>(p.scale_bits);
    bool bshd = (p.flags & 1u) != 0u;
    bool causal = (p.flags & 2u) != 0u;
    bool has_mask = (p.flags & 4u) != 0u;
    bool mask_batched = (p.flags & 8u) != 0u;

    uint num_q_tiles = (S_q + uint(BM) - 1u) / uint(BM);
    if (tgid.x >= num_q_tiles) return;
    uint q_tile = causal ? (num_q_tiles - 1u - tgid.x) : tgid.x;
    uint q_blk = q_tile * uint(BM);
    uint bh = tgid.y;
    if (q_blk >= S_q) return;

    uint b = bh / H_q;
    uint hq = bh % H_q;
    uint hkv = hq / (H_q / H_kv);
    long diag_shift = long(S_kv) - long(S_q);

    uint k_limit = S_kv;
    if (causal) {
        long max_q = long(min(S_q - 1u, q_blk + uint(BM) - 1u));
        long lim = max_q + diag_shift + 1L;
        k_limit = (lim <= 0L) ? 0u : ((ulong(lim) > ulong(S_kv)) ? S_kv : uint(lim));
    }

    ulong q_row_stride = bshd ? (ulong(H_q) * D) : ulong(D);
    ulong kv_row_stride = bshd ? (ulong(H_kv) * D) : ulong(D);
    ulong q_base = bshd ? ((ulong(b) * S_q) * q_row_stride + ulong(hq) * D)
                        : ((ulong(b) * H_q + hq) * S_q * D);
    ulong kv_base = bshd ? ((ulong(b) * S_kv) * kv_row_stride + ulong(hkv) * D)
                         : ((ulong(b) * H_kv + hkv) * S_kv * D);
    ulong m_base = mask_batched ? (ulong(b) * S_kv) : 0ul;

    /* Disjoint per-simdgroup SMEM slice so S and P never alias across simdgroups (zero TG barriers!) */
    threadgroup float *sg_s_ptr = smem_s + sid * uint(SG_SLICE_FLOATS);
    threadgroup float *sg_p_ptr = sg_s_ptr;

    constexpr auto desc_qk = matmul2d_descriptor(
        16, BN, D, false, true, false, matmul2d_descriptor::mode::multiply
    );
    constexpr auto desc_pv = matmul2d_descriptor(
        16, D, BN, false, false, false, matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc_qk, execution_simdgroup> op_qk;
    matmul2d<desc_pv, execution_simdgroup> op_pv;

    auto Q_dev = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device float *>(Q + q_base), dextents<int32_t, 2>{int32_t(q_row_stride), int32_t(S_q)}
    );
    auto K_dev = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device float *>(K + kv_base), dextents<int32_t, 2>{int32_t(kv_row_stride), int32_t(S_kv)}
    );
    auto V_dev = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device float *>(V + kv_base), dextents<int32_t, 2>{int32_t(kv_row_stride), int32_t(S_kv)}
    );
    auto S_t = tensor<threadgroup float, extents<int32_t, S_STRIDE, 16>, tensor_inline>(
        sg_s_ptr, extents<int32_t, S_STRIDE, 16>()
    );
    auto P_t = tensor<threadgroup float, extents<int32_t, P_STRIDE, 16>, tensor_inline>(
        sg_p_ptr, extents<int32_t, P_STRIDE, 16>()
    );

    int sg_row0 = int(sid) * 16;
    if (q_blk + uint(sg_row0) >= S_q) return;

    auto Q_sg = Q_dev.template slice<D, dynamic_extent>(0, int32_t(q_blk) + sg_row0);
    auto S_sg = S_t.template slice<BN, 16>(0, 0);
    auto P_sg = P_t.template slice<BN, 16>(0, 0);
    auto V_proto = V_dev.template slice<D, dynamic_extent>(0, 0);

    auto o_coop = op_pv.template get_destination_cooperative_tensor<decltype(P_sg), decltype(V_proto), float>();
    for (uint i = 0u; i < o_coop.get_capacity(); ++i) {
        if (o_coop.is_valid_element(i)) o_coop[i] = 0.0f;
    }

    uint r_local = lid >> 1;      /* 0..15 */
    uint half_lane = lid & 1u;    /* 0..1 */
    uint q_row_global = q_blk + uint(sg_row0) + r_local;
    float m_prev = -INFINITY;
    float l_prev = 0.0f;

    uint sg_k_limit = k_limit;
    if (causal) {
        long sg_max_q = long(min(S_q - 1u, q_blk + uint(sg_row0) + 15u));
        long lim = sg_max_q + diag_shift + 1L;
        sg_k_limit = (lim <= 0L) ? 0u : ((ulong(lim) > ulong(S_kv)) ? S_kv : uint(lim));
    }

    for (uint k0 = 0u; k0 < sg_k_limit; k0 += uint(BN)) {
        auto K_sub = K_dev.template slice<D, dynamic_extent>(0, int32_t(k0));
        auto V_sub = V_dev.template slice<D, dynamic_extent>(0, int32_t(k0));

        /* 1. S = Q @ K^T via NAX matmul2d */
        op_qk.run(Q_sg, K_sub, S_sg);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        /* 2. Exact online softmax in registers */
        constexpr uint COLS_PER_LANE = uint(BN / 2);
        float s_vals[COLS_PER_LANE];
        float local_max = -INFINITY;
        uint col_base = half_lane * COLS_PER_LANE;
        uint s_row_off = r_local * uint(S_STRIDE) + col_base;
        for (uint j = 0u; j < COLS_PER_LANE; j++) {
            uint gk = k0 + col_base + j;
            float sv = sg_s_ptr[s_row_off + j] * scale;
            bool masked = (gk >= S_kv) || (causal && long(gk) > long(q_row_global) + diag_shift);
            if (!masked && has_mask && mask[m_base + gk] == 0) masked = true;
            if (masked) sv = -INFINITY;
            s_vals[j] = sv;
            local_max = (isnan(local_max) || isnan(sv)) ? NAN : max(local_max, sv);
        }
        float peer_max = simd_shuffle_xor(local_max, 1u);
        float row_max = (isnan(local_max) || isnan(peer_max)) ? NAN : max(local_max, peer_max);

        float p_vals[COLS_PER_LANE];
        float alpha_o = 1.0f;
        float alog2_o = 0.0f;
        bool local_tiny_p = false;
        if (isnan(row_max) || isnan(l_prev)) {
            m_prev = NAN;
            l_prev = NAN;
            alpha_o = NAN;
            for (uint j = 0u; j < COLS_PER_LANE; j++) p_vals[j] = 0.0f;
        } else if (row_max == -INFINITY) {
            for (uint j = 0u; j < COLS_PER_LANE; j++) p_vals[j] = 0.0f;
            alpha_o = 1.0f;
        } else {
            float m_new = (l_prev == 0.0f) ? row_max : max(m_prev, row_max);
            float d_a = (l_prev > 0.0f) ? ((m_prev - m_new) * DFM_LOG2E) : -INFINITY;
            float alpha = (l_prev > 0.0f) ? exp2(d_a) : 0.0f;
            float local_sum = 0.0f;
            float p_f[COLS_PER_LANE];
            for (uint j = 0u; j < COLS_PER_LANE; j++) {
                if (s_vals[j] == -INFINITY) {
                    p_f[j] = 0.0f;
                } else {
                    float dp = (s_vals[j] - m_new) * DFM_LOG2E;
                    if (dp <= -120.0f) {
                        p_f[j] = 0.0f;
                        local_tiny_p = true;
                    } else {
                        float pv = exp2(dp);
                        p_f[j] = pv;
                        local_sum += pv;
                    }
                }
            }
            float row_sum = local_sum + simd_shuffle_xor(local_sum, 1u);
            float l_old = l_prev * alpha;
            float l_new = l_old + row_sum;
            float w_cur;
            if (l_prev > 0.0f && d_a <= -120.0f) {
                alog2_o = d_a + log2(l_prev / l_new);
                alpha_o = 0.0f;
                w_cur = 1.0f;
            } else if (row_sum <= l_old) {
                w_cur = (l_new > 0.0f) ? (row_sum / l_new) : 0.0f;
                alpha_o = 1.0f - w_cur;
            } else {
                alpha_o = (l_new > 0.0f) ? (l_old / l_new) : 0.0f;
                w_cur = 1.0f - alpha_o;
            }
            float p_scale = (row_sum > 0.0f) ? (w_cur / row_sum) : 0.0f;
            for (uint j = 0u; j < COLS_PER_LANE; j++) p_vals[j] = p_f[j] * p_scale;
            m_prev = m_new;
            l_prev = l_new;
        }

        if (half_lane == 0u) {
            uint row_slot = uint(sg_row0) + r_local;
            smem_alpha[row_slot] = alpha_o;
            smem_alog2[row_slot] = alog2_o;
            smem_mnew[row_slot] = m_prev;
            smem_lnew[row_slot] = l_prev;
        }
        bool any_tiny_p = simd_any(local_tiny_p);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        /* 3a. Rescale O accumulator (using two-step log2 scaling for extreme score gaps) */
        for (uint i = 0u; i < o_coop.get_capacity(); ++i) {
            if (o_coop.is_valid_element(i)) {
                auto idx = o_coop.get_multidimensional_index(i);
                uint row_slot = uint(sg_row0) + uint(idx[1]);
                float dl2 = smem_alog2[row_slot];
                if (dl2 < 0.0f) {
                    o_coop[i] = dfm_scale_exp2_f32(o_coop[i], dl2);
                } else {
                    o_coop[i] *= smem_alpha[row_slot];
                }
            }
        }

        /* 3b. Cold path: preserve sub-2^-120 weight contributions when V is large (before sg_p_ptr aliases sg_s_ptr) */
        if (any_tiny_p) {
            for (uint i = 0u; i < o_coop.get_capacity(); ++i) {
                if (o_coop.is_valid_element(i)) {
                    auto idx = o_coop.get_multidimensional_index(i);
                    uint r_loc = uint(idx[1]);
                    uint q_row_i = q_blk + uint(sg_row0) + r_loc;
                    uint c = uint(idx[0]);
                    if (q_row_i < S_q && c < uint(D)) {
                        uint row_slot = uint(sg_row0) + r_loc;
                        float mn = smem_mnew[row_slot];
                        float ln = smem_lnew[row_slot];
                        if (ln > 0.0f && isfinite(ln) && isfinite(mn)) {
                            float log_ln = log2(ln);
                            for (uint k = 0u; k < uint(BN); k++) {
                                uint gk = k0 + k;
                                if (gk >= S_kv) break;
                                if (causal && long(gk) > long(q_row_i) + diag_shift) continue;
                                if (has_mask && mask[m_base + gk] == 0) continue;
                                float sv = sg_s_ptr[r_loc * uint(S_STRIDE) + k] * scale;
                                if (sv != -INFINITY && !isnan(sv)) {
                                    float dp = (sv - mn) * DFM_LOG2E;
                                    if (dp <= -120.0f) {
                                        float vv = V[kv_base + ulong(gk) * kv_row_stride + c];
                                        o_coop[i] += dfm_scale_exp2_f32(vv, dp - log_ln);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        /* 3c. Write P tile and accumulate P @ V via NAX matmul2d */
        uint p_row_off = r_local * uint(P_STRIDE) + col_base;
        for (uint j = 0u; j < COLS_PER_LANE; j++) {
            sg_p_ptr[p_row_off + j] = p_vals[j];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        op_pv.run(P_sg, V_sub, o_coop);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (half_lane == 0u) {
        smem_alpha[uint(sg_row0) + r_local] = (l_prev > 0.0f && isfinite(l_prev)) ? 1.0f : NAN;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = 0u; i < o_coop.get_capacity(); ++i) {
        if (o_coop.is_valid_element(i)) {
            auto idx = o_coop.get_multidimensional_index(i);
            uint r_loc = uint(idx[1]);
            uint r = q_blk + uint(sg_row0) + r_loc;
            uint c = uint(idx[0]);
            if (r < S_q && c < uint(D)) {
                float inv = smem_alpha[uint(sg_row0) + r_loc];
                float val = isnan(inv) ? inv : o_coop[i];
                O[q_base + ulong(r) * q_row_stride + c] = val;
            }
        }
    }
}

/* Register-softmax NAX FlashAttention Prefill for bf16/f16 (zero S/alpha SMEM, 5 KB P SMEM!) */
template <typename T, int D>
__attribute__((always_inline)) static void dfm_flash_prefill_reg32_impl(
    const device T *Q,
    const device T *K,
    const device T *V,
    const device uchar *mask,
    device T *O,
    constant FlashPrefillParams &p,
    threadgroup T *smem_p,
    uint2 tgid,
    uint sid,
    uint lid
) {
    constexpr int BM = 64;
    constexpr int BN = 32;
    constexpr int P_STRIDE = 40;
    constexpr int D_BLKS = D / 16;
    using Vec4 = vec<T, 4>;

    uint B = p.B;
    uint H_q = p.H_q;
    uint H_kv = p.H_kv;
    uint S_q = p.S_q;
    uint S_kv = p.S_kv;
    if (S_q == 0u || ulong(tgid.y) >= ulong(B) * ulong(H_q)) return;
    float scale = as_type<float>(p.scale_bits);
    bool bshd = (p.flags & 1u) != 0u;
    bool causal = (p.flags & 2u) != 0u;
    bool has_mask = (p.flags & 4u) != 0u;
    bool mask_batched = (p.flags & 8u) != 0u;

    uint num_q_tiles = (S_q + uint(BM) - 1u) / uint(BM);
    if (tgid.x >= num_q_tiles) return;
    uint q_tile = causal ? (num_q_tiles - 1u - tgid.x) : tgid.x;
    uint q_blk = q_tile * uint(BM);
    uint bh = tgid.y;
    if (q_blk >= S_q) return;

    uint b = bh / H_q;
    uint hq = bh % H_q;
    uint hkv = hq / (H_q / H_kv);
    long diag_shift = long(S_kv) - long(S_q);

    ulong q_row_stride = bshd ? (ulong(H_q) * D) : ulong(D);
    ulong kv_row_stride = bshd ? (ulong(H_kv) * D) : ulong(D);
    ulong q_base = bshd ? ((ulong(b) * S_q) * q_row_stride + ulong(hq) * D)
                        : ((ulong(b) * H_q + hq) * S_q * D);
    ulong kv_base = bshd ? ((ulong(b) * S_kv) * kv_row_stride + ulong(hkv) * D)
                         : ((ulong(b) * H_kv + hkv) * S_kv * D);
    ulong m_base = mask_batched ? (ulong(b) * S_kv) : 0ul;

    int sg_row0 = int(sid) * 16;
    if (q_blk + uint(sg_row0) >= S_q) return;

    threadgroup T *sg_p = smem_p + sid * uint(16 * P_STRIDE);

    constexpr auto desc_qk = matmul2d_descriptor(
        16, BN, D, false, true, false, matmul2d_descriptor::mode::multiply
    );
    constexpr auto desc_pv = matmul2d_descriptor(
        16, D, BN, false, false, false, matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc_qk, execution_simdgroup> op_qk;
    matmul2d<desc_pv, execution_simdgroup> op_pv;

    auto Q_dev = tensor<device T, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device T *>(Q + q_base), dextents<int32_t, 2>{int32_t(q_row_stride), int32_t(S_q)}
    );
    auto K_dev = tensor<device T, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device T *>(K + kv_base), dextents<int32_t, 2>{int32_t(kv_row_stride), int32_t(S_kv)}
    );
    auto V_dev = tensor<device T, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device T *>(V + kv_base), dextents<int32_t, 2>{int32_t(kv_row_stride), int32_t(S_kv)}
    );
    auto P_t = tensor<threadgroup T, extents<int32_t, P_STRIDE, 16>, tensor_inline>(
        sg_p, extents<int32_t, P_STRIDE, 16>()
    );

    auto Q_sg_dyn = Q_dev.template slice<D, dynamic_extent>(0, int32_t(q_blk) + sg_row0);
    auto K_proto = K_dev.template slice<D, dynamic_extent>(0, 0);
    auto P_sg = P_t.template slice<BN, 16>(0, 0);
    auto V_proto = V_dev.template slice<D, dynamic_extent>(0, 0);

    auto s_coop = op_qk.template get_destination_cooperative_tensor<decltype(Q_sg_dyn), decltype(K_proto), float>();
    auto o_coop = op_pv.template get_destination_cooperative_tensor<decltype(P_sg), decltype(V_proto), float>();
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < uint(D_BLKS * 8); ++i) o_coop[i] = 0.0f;

    uint qid = lid >> 2;
    uint sc_y = (qid & 4u) | ((lid >> 1) & 3u);
    uint sc_x = ((qid & 2u) | (lid & 1u)) << 2;
    uint qr0 = q_blk + uint(sg_row0) + sc_y;
    uint qr1 = qr0 + 8u;

    float m0 = -INFINITY, l0 = 0.0f, wsum0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f, wsum1 = 0.0f;

    long sg_min_q = long(q_blk + uint(sg_row0));
    bool q_in_bounds = (q_blk + uint(sg_row0) + 16u <= S_q);
    uint sg_k_limit = S_kv;
    if (causal) {
        long sg_max_q = long(min(S_q - 1u, q_blk + uint(sg_row0) + 15u));
        long lim = sg_max_q + diag_shift + 1L;
        sg_k_limit = (lim <= 0L) ? 0u : ((ulong(lim) > ulong(S_kv)) ? S_kv : uint(lim));
    }

    for (uint k0 = 0u; k0 < sg_k_limit; k0 += uint(BN)) {
        bool kv_in_bounds = (k0 + uint(BN) <= S_kv);
        if (q_in_bounds && kv_in_bounds) {
            auto Q_sg_full = Q_dev.template slice<D, 16>(0, int32_t(q_blk) + sg_row0);
            auto K_sub_full = K_dev.template slice<D, BN>(0, int32_t(k0));
            op_qk.run(Q_sg_full, K_sub_full, s_coop);
        } else {
            auto K_sub_dyn = K_dev.template slice<D, dynamic_extent>(0, int32_t(k0));
            op_qk.run(Q_sg_dyn, K_sub_dyn, s_coop);
        }

        float s0[8] = {
            s_coop[0], s_coop[1], s_coop[2], s_coop[3],
            s_coop[8], s_coop[9], s_coop[10], s_coop[11]
        };
        float s1[8] = {
            s_coop[4], s_coop[5], s_coop[6], s_coop[7],
            s_coop[12], s_coop[13], s_coop[14], s_coop[15]
        };

        bool interior = !has_mask && (k0 + uint(BN) <= S_kv) &&
                        (!causal || (long(k0 + uint(BN) - 1u) <= sg_min_q + diag_shift));
        float lm0 = -INFINITY, lm1 = -INFINITY;
        if (interior) {
            #pragma clang loop unroll(full)
            for (int j = 0; j < 8; j++) {
                s0[j] *= scale;
                s1[j] *= scale;
                lm0 = (isnan(lm0) || isnan(s0[j])) ? NAN : max(lm0, s0[j]);
                lm1 = (isnan(lm1) || isnan(s1[j])) ? NAN : max(lm1, s1[j]);
            }
        } else {
            #pragma clang loop unroll(full)
            for (int j = 0; j < 8; j++) {
                uint gk = k0 + sc_x + uint((j & 3) + ((j >> 2) * 16));
                bool oob = (gk >= S_kv);
                bool km = !oob && has_mask && (mask[m_base + gk] == 0);
                bool msk0 = oob || km || (causal && long(gk) > long(qr0) + diag_shift);
                bool msk1 = oob || km || (causal && long(gk) > long(qr1) + diag_shift);
                s0[j] = msk0 ? -INFINITY : (s0[j] * scale);
                s1[j] = msk1 ? -INFINITY : (s1[j] * scale);
                lm0 = (isnan(lm0) || isnan(s0[j])) ? NAN : max(lm0, s0[j]);
                lm1 = (isnan(lm1) || isnan(s1[j])) ? NAN : max(lm1, s1[j]);
            }
        }

        auto smax4 = [](float v) {
            float x1 = simd_shuffle_xor(v, 1u);
            v = (isnan(v) || isnan(x1)) ? NAN : max(v, x1);
            float x8 = simd_shuffle_xor(v, 8u);
            return (isnan(v) || isnan(x8)) ? NAN : max(v, x8);
        };
        float rm0 = smax4(lm0);
        float rm1 = smax4(lm1);

        float a0 = 1.0f, a1 = 1.0f;
        T p0[8], p1[8];
        if (isnan(rm0) || isnan(l0)) {
            m0 = NAN; l0 = NAN; wsum0 = NAN; a0 = NAN;
            #pragma clang loop unroll(full)
            for (int j = 0; j < 8; j++) p0[j] = T(0.0f);
        } else if (rm0 == -INFINITY) {
            #pragma clang loop unroll(full)
            for (int j = 0; j < 8; j++) p0[j] = T(0.0f);
        } else {
            /* Half-scaled rounded-weight convex combination: prevents V=BF16_MAX/F16_MAX matmul2d
             * overflow while tracking exact rounded weight sum wsum to eliminate weight-rounding bias. */
            float pf0[8];
            float ls0 = 0.0f;
            #pragma clang loop unroll(full)
            for (int j = 0; j < 8; j++) {
                float pv = (s0[j] == -INFINITY) ? 0.0f : exp2((s0[j] - rm0) * DFM_LOG2E);
                pf0[j] = pv;
                ls0 += pv;
            }
            float rs0 = ls0 + simd_shuffle_xor(ls0, 1u);
            rs0 += simd_shuffle_xor(rs0, 8u);
            float mn0 = (l0 == 0.0f) ? rm0 : max(m0, rm0);
            float l_old0 = (l0 > 0.0f) ? (l0 * exp2((m0 - mn0) * DFM_LOG2E)) : 0.0f;
            float l_cur0 = rs0 * exp2((rm0 - mn0) * DFM_LOG2E);
            float l_new0 = l_old0 + l_cur0;
            float w_cur0;
            if (l_cur0 <= l_old0) {
                w_cur0 = l_cur0 / l_new0;
                a0 = 1.0f - w_cur0;
            } else {
                a0 = l_old0 / l_new0;
                w_cur0 = 1.0f - a0;
            }
            float p_scale0 = (0.5f * w_cur0) / rs0;
            float lw0 = 0.0f;
            #pragma clang loop unroll(full)
            for (int j = 0; j < 8; j++) {
                T pq = T(pf0[j] * p_scale0);
                p0[j] = pq;
                lw0 += float(pq);
            }
            float rw0 = lw0 + simd_shuffle_xor(lw0, 1u);
            rw0 += simd_shuffle_xor(rw0, 8u);
            wsum0 = fma(wsum0, a0, rw0);
            l0 = l_new0;
            m0 = mn0;
        }

        if (isnan(rm1) || isnan(l1)) {
            m1 = NAN; l1 = NAN; wsum1 = NAN; a1 = NAN;
            #pragma clang loop unroll(full)
            for (int j = 0; j < 8; j++) p1[j] = T(0.0f);
        } else if (rm1 == -INFINITY) {
            #pragma clang loop unroll(full)
            for (int j = 0; j < 8; j++) p1[j] = T(0.0f);
        } else {
            float pf1[8];
            float ls1 = 0.0f;
            #pragma clang loop unroll(full)
            for (int j = 0; j < 8; j++) {
                float pv = (s1[j] == -INFINITY) ? 0.0f : exp2((s1[j] - rm1) * DFM_LOG2E);
                pf1[j] = pv;
                ls1 += pv;
            }
            float rs1 = ls1 + simd_shuffle_xor(ls1, 1u);
            rs1 += simd_shuffle_xor(rs1, 8u);
            float mn1 = (l1 == 0.0f) ? rm1 : max(m1, rm1);
            float l_old1 = (l1 > 0.0f) ? (l1 * exp2((m1 - mn1) * DFM_LOG2E)) : 0.0f;
            float l_cur1 = rs1 * exp2((rm1 - mn1) * DFM_LOG2E);
            float l_new1 = l_old1 + l_cur1;
            float w_cur1;
            if (l_cur1 <= l_old1) {
                w_cur1 = l_cur1 / l_new1;
                a1 = 1.0f - w_cur1;
            } else {
                a1 = l_old1 / l_new1;
                w_cur1 = 1.0f - a1;
            }
            float p_scale1 = (0.5f * w_cur1) / rs1;
            float lw1 = 0.0f;
            #pragma clang loop unroll(full)
            for (int j = 0; j < 8; j++) {
                T pq = T(pf1[j] * p_scale1);
                p1[j] = pq;
                lw1 += float(pq);
            }
            float rw1 = lw1 + simd_shuffle_xor(lw1, 1u);
            rw1 += simd_shuffle_xor(rw1, 8u);
            wsum1 = fma(wsum1, a1, rw1);
            l1 = l_new1;
            m1 = mn1;
        }

        *reinterpret_cast<threadgroup Vec4 *>(sg_p + sc_y * uint(P_STRIDE) + sc_x) =
            Vec4(p0[0], p0[1], p0[2], p0[3]);
        *reinterpret_cast<threadgroup Vec4 *>(sg_p + sc_y * uint(P_STRIDE) + sc_x + 16u) =
            Vec4(p0[4], p0[5], p0[6], p0[7]);
        *reinterpret_cast<threadgroup Vec4 *>(sg_p + (sc_y + 8u) * uint(P_STRIDE) + sc_x) =
            Vec4(p1[0], p1[1], p1[2], p1[3]);
        *reinterpret_cast<threadgroup Vec4 *>(sg_p + (sc_y + 8u) * uint(P_STRIDE) + sc_x + 16u) =
            Vec4(p1[4], p1[5], p1[6], p1[7]);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (k0 > 0u) {
            #pragma clang loop unroll(full)
            for (uint blk = 0u; blk < uint(D_BLKS); blk++) {
                uint base = blk * 8u;
                o_coop[base + 0u] *= a0; o_coop[base + 1u] *= a0;
                o_coop[base + 2u] *= a0; o_coop[base + 3u] *= a0;
                o_coop[base + 4u] *= a1; o_coop[base + 5u] *= a1;
                o_coop[base + 6u] *= a1; o_coop[base + 7u] *= a1;
            }
        }
        if (kv_in_bounds) {
            auto V_sub_full = V_dev.template slice<D, BN>(0, int32_t(k0));
            op_pv.run(P_sg, V_sub_full, o_coop);
        } else {
            auto V_sub_dyn = V_dev.template slice<D, dynamic_extent>(0, int32_t(k0));
            op_pv.run(P_sg, V_sub_dyn, o_coop);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inv0 = (l0 > 0.0f && isfinite(l0) && wsum0 > 0.0f && isfinite(wsum0)) ? (1.0f / wsum0) : NAN;
    float inv1 = (l1 > 0.0f && isfinite(l1) && wsum1 > 0.0f && isfinite(wsum1)) ? (1.0f / wsum1) : NAN;
    bool aligned_o = ((ulong(O + q_base) & 7ul) == 0ul);
    #pragma clang loop unroll(full)
    for (uint blk = 0u; blk < uint(D_BLKS); blk++) {
        uint c = blk * 16u + sc_x;
        uint base = blk * 8u;
        if (qr0 < S_q) {
            float4 v0 = isnan(inv0) ? float4(NAN)
                : float4(o_coop[base + 0u], o_coop[base + 1u], o_coop[base + 2u], o_coop[base + 3u]) * inv0;
            device T *dst0 = O + q_base + ulong(qr0) * q_row_stride + c;
            if (aligned_o) {
                *reinterpret_cast<device Vec4 *>(dst0) = Vec4(v0);
            } else {
                dst0[0] = T(v0.x); dst0[1] = T(v0.y); dst0[2] = T(v0.z); dst0[3] = T(v0.w);
            }
        }
        if (qr1 < S_q) {
            float4 v1 = isnan(inv1) ? float4(NAN)
                : float4(o_coop[base + 4u], o_coop[base + 5u], o_coop[base + 6u], o_coop[base + 7u]) * inv1;
            device T *dst1 = O + q_base + ulong(qr1) * q_row_stride + c;
            if (aligned_o) {
                *reinterpret_cast<device Vec4 *>(dst1) = Vec4(v1);
            } else {
                dst1[0] = T(v1.x); dst1[1] = T(v1.y); dst1[2] = T(v1.z); dst1[3] = T(v1.w);
            }
        }
    }
}

#define DEFINE_FLASH_PREFILL_REG(NAME, T, D)                                              \
kernel void dfm_m4_flash_prefill_##NAME(                                                  \
    const device T *Q [[buffer(0)]],                                                      \
    const device T *K [[buffer(1)]],                                                      \
    const device T *V [[buffer(2)]],                                                      \
    const device uchar *mask [[buffer(3)]],                                               \
    device T *O [[buffer(4)]],                                                            \
    constant FlashPrefillParams &p [[buffer(5)]],                                         \
    uint2 tgid [[threadgroup_position_in_grid]],                                          \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    threadgroup T smem_p[4 * 16 * 40];                                                    \
    dfm_flash_prefill_reg32_impl<T, D>(Q, K, V, mask, O, p, smem_p, tgid, sid, lid);      \
}

#define DEFINE_FLASH_PREFILL_F32(NAME, D, BM, BN, TPB)                                    \
kernel void dfm_m4_flash_prefill_##NAME(                                                  \
    const device float *Q [[buffer(0)]],                                                  \
    const device float *K [[buffer(1)]],                                                  \
    const device float *V [[buffer(2)]],                                                  \
    const device uchar *mask [[buffer(3)]],                                               \
    device float *O [[buffer(4)]],                                                        \
    constant FlashPrefillParams &p [[buffer(5)]],                                         \
    uint2 tgid [[threadgroup_position_in_grid]],                                          \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    constexpr int _SG_S = 16 * (BN + 4);                                                  \
    constexpr int _SG_P = 16 * (BN + 8);                                                  \
    constexpr int _SG_SL = (_SG_S > _SG_P) ? _SG_S : _SG_P;                               \
    constexpr int _SF = (BM / 16) * _SG_SL;                                               \
    threadgroup float smem_s[_SF];                                                        \
    threadgroup float smem_alpha[BM];                                                     \
    threadgroup float smem_alog2[BM];                                                     \
    threadgroup float smem_mnew[BM];                                                      \
    threadgroup float smem_lnew[BM];                                                      \
    dfm_flash_prefill_nax_f32_impl<D, BM, BN, TPB>(                                       \
        Q, K, V, mask, O, p, smem_s, smem_alpha, smem_alog2, smem_mnew, smem_lnew,        \
        tgid, sid, lid                                                                    \
    );                                                                                    \
}

DEFINE_FLASH_PREFILL_REG(d64_bf16,  bfloat,  64)
DEFINE_FLASH_PREFILL_REG(d128_bf16, bfloat, 128)
DEFINE_FLASH_PREFILL_REG(d64_f16,   half,    64)
DEFINE_FLASH_PREFILL_REG(d128_f16,  half,   128)
DEFINE_FLASH_PREFILL_F32(d64_f32,    64, 64, 32, 128)
DEFINE_FLASH_PREFILL_F32(d128_f32,  128, 64, 32, 128)

/* =========================================================================
 * Group G: SplitSwiGLU, QuantDequant, Gather, Copy, Slice, Iota, Elem, Cast, ArgReduce
 * ========================================================================= */

template <typename T>
static void dfm_split_swiglu_impl(
    const device T *src,
    device T *out,
    constant SplitSwigluParams &p,
    uint2 gid,
    uint2 grid_size
) {
    bool silu_on_up = (p.flags & 1u) != 0u;
    if constexpr (!is_same_v<T, float>) {
        if ((p.flags & 2u) != 0u && ((ulong(src) & 7ul) == 0ul) && ((ulong(out) & 7ul) == 0ul)) {
            uint dst4 = p.dst_last >> 2;
            uint col4 = gid.x;
            if (col4 >= dst4) return;
            using Vec4 = vec<T, 4>;
            uint src4 = p.src_last >> 2;
            uint go4 = p.gate_off >> 2;
            uint uo4 = p.up_off >> 2;
            const device Vec4 *s4 = reinterpret_cast<const device Vec4 *>(src);
            device Vec4 *o4 = reinterpret_cast<device Vec4 *>(out);
            for (ulong r = ulong(gid.y); r < ulong(p.rows); r += ulong(grid_size.y)) {
                ulong sbase = r * src4;
                float4 g = float4(s4[sbase + go4 + col4]);
                float4 u = float4(s4[sbase + uo4 + col4]);
                float4 act = silu_on_up
                    ? (g * (u / (1.0f + exp(-u))))
                    : ((g / (1.0f + exp(-g))) * u);
                o4[r * dst4 + col4] = Vec4(act);
            }
            return;
        }
    }
    uint col = gid.x;
    if (col >= p.dst_last) return;
    for (ulong r = ulong(gid.y); r < ulong(p.rows); r += ulong(grid_size.y)) {
        ulong sbase = r * p.src_last;
        float g = float(src[sbase + p.gate_off + col]);
        float u = float(src[sbase + p.up_off + col]);
        float act = silu_on_up
            ? (g * (u / (1.0f + exp(-u))))
            : ((g / (1.0f + exp(-g))) * u);
        out[r * p.dst_last + col] = T(act);
    }
}

#define DEFINE_SPLIT_SWIGLU(SFX, T)                                                       \
kernel void dfm_m4_split_swiglu_##SFX(                                                    \
    const device T *src [[buffer(0)]],                                                    \
    device T *out [[buffer(1)]],                                                          \
    constant SplitSwigluParams &p [[buffer(2)]],                                          \
    uint2 gid [[thread_position_in_grid]],                                                \
    uint2 grid_size [[threads_per_grid]]                                                  \
) {                                                                                       \
    dfm_split_swiglu_impl<T>(src, out, p, gid, grid_size);                                \
}

DEFINE_SPLIT_SWIGLU(bf16, bfloat)
DEFINE_SPLIT_SWIGLU(f16,  half)
DEFINE_SPLIT_SWIGLU(f32,  float)

template <typename T>
static void dfm_quant_dequant_impl(
    const device uint *packed,
    const device T *scales,
    const device T *biases,
    device T *dst,
    constant QuantDequantParams &p,
    uint gid
) {
    uint k_chunks = p.k_in >> 4;
    if (gid >= p.rows * k_chunks) return;
    uint row = gid / k_chunks;
    uint c_idx = gid - row * k_chunks;
    uint num_groups = p.k_in / p.group_size;
    uint g_idx = (c_idx << 4) / p.group_size;
    ulong g_off = ulong(row) * num_groups + g_idx;
    bool has_bias = (p.has_bias != 0u);
    float sc = float(scales[g_off]);
    float bi = has_bias ? float(biases[g_off]) : 0.0f;
    ulong dst_off = ulong(row) * p.k_in + ulong(c_idx << 4);

    if (p.bits == 4u) {
        uint k_words = p.k_in >> 3;
        ulong w_off = ulong(row) * k_words + ulong(c_idx << 1);
        float sub_bias = has_bias ? 128.0f : 136.0f;
        uint w0 = packed[w_off];
        uint w1 = packed[w_off + 1ul];
        float4 o0 = has_bias ? fma(dfm_unpack_w4_lo4(w0, sub_bias), sc, bi) : (dfm_unpack_w4_lo4(w0, sub_bias) * sc);
        float4 o1 = has_bias ? fma(dfm_unpack_w4_hi4(w0, sub_bias), sc, bi) : (dfm_unpack_w4_hi4(w0, sub_bias) * sc);
        float4 o2 = has_bias ? fma(dfm_unpack_w4_lo4(w1, sub_bias), sc, bi) : (dfm_unpack_w4_lo4(w1, sub_bias) * sc);
        float4 o3 = has_bias ? fma(dfm_unpack_w4_hi4(w1, sub_bias), sc, bi) : (dfm_unpack_w4_hi4(w1, sub_bias) * sc);
        dst[dst_off + 0]  = T(o0.x); dst[dst_off + 1]  = T(o0.y); dst[dst_off + 2]  = T(o0.z); dst[dst_off + 3]  = T(o0.w);
        dst[dst_off + 4]  = T(o1.x); dst[dst_off + 5]  = T(o1.y); dst[dst_off + 6]  = T(o1.z); dst[dst_off + 7]  = T(o1.w);
        dst[dst_off + 8]  = T(o2.x); dst[dst_off + 9]  = T(o2.y); dst[dst_off + 10] = T(o2.z); dst[dst_off + 11] = T(o2.w);
        dst[dst_off + 12] = T(o3.x); dst[dst_off + 13] = T(o3.y); dst[dst_off + 14] = T(o3.z); dst[dst_off + 15] = T(o3.w);
    } else {
        uint k_words = p.k_in >> 2;
        ulong w_off = ulong(row) * k_words + ulong(c_idx << 2);
        float sub_bias = has_bias ? 0.0f : 128.0f;
        for (uint wi = 0u; wi < 4u; wi++) {
            float4 q = dfm_unpack_w8_4(packed[w_off + wi], sub_bias);
            float4 o = has_bias ? fma(q, sc, bi) : (q * sc);
            dst[dst_off + wi * 4u + 0u] = T(o.x);
            dst[dst_off + wi * 4u + 1u] = T(o.y);
            dst[dst_off + wi * 4u + 2u] = T(o.z);
            dst[dst_off + wi * 4u + 3u] = T(o.w);
        }
    }
}

#define DEFINE_QUANT_DEQUANT(SFX, T)                                                      \
kernel void dfm_m4_quant_dequant_##SFX(                                                   \
    const device uint *packed [[buffer(0)]],                                              \
    const device T *scales [[buffer(1)]],                                                 \
    const device T *biases [[buffer(2)]],                                                 \
    device T *dst [[buffer(3)]],                                                          \
    constant QuantDequantParams &p [[buffer(4)]],                                         \
    uint gid [[thread_position_in_grid]]                                                  \
) {                                                                                       \
    dfm_quant_dequant_impl<T>(packed, scales, biases, dst, p, gid);                       \
}

DEFINE_QUANT_DEQUANT(bf16, bfloat)
DEFINE_QUANT_DEQUANT(f16,  half)
DEFINE_QUANT_DEQUANT(f32,  float)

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

template <typename T, bool INPLACE>
static void dfm_elem_binary_impl(
    const device T *a,
    const device T *b,
    device T *out,
    constant ElemBinaryParams &p,
    uint gid
) {
    if (gid >= p.total_elems) return;
    uint a_idx = (p.a_is_scalar != 0u) ? 0u : gid;
    float va = INPLACE ? float(out[a_idx]) : float(a[a_idx]);
    float vb = ((p.flags & 1u) != 0u)
        ? float(T(as_type<float>(p.scalar_b_bits)))
        : float(b[(p.b_is_scalar != 0u) ? 0u : gid]);
    float r = 0.0f;
    switch (p.op) {
        case 0u: r = va + vb; break;
        case 1u: r = va - vb; break;
        case 2u: r = va * vb; break;
        case 3u: r = va / vb; break;
        case 4u: r = (isnan(va) || isnan(vb)) ? NAN : max(va, vb); break;
        case 5u: r = (isnan(va) || isnan(vb)) ? NAN : min(va, vb); break;
        default: r = va; break;
    }
    out[gid] = T(r);
}

#define DEFINE_ELEM_BINARY(SFX, T)                                                        \
kernel void dfm_m4_elem_binary_##SFX(                                                     \
    const device T *a [[buffer(0)]],                                                      \
    const device T *b [[buffer(1)]],                                                      \
    device T *out [[buffer(2)]],                                                          \
    constant ElemBinaryParams &p [[buffer(3)]],                                           \
    uint gid [[thread_position_in_grid]]                                                  \
) {                                                                                       \
    dfm_elem_binary_impl<T, false>(a, b, out, p, gid);                                    \
}                                                                                         \
kernel void dfm_m4_elem_binary_##SFX##_inplace(                                           \
    const device T *a [[buffer(0)]],                                                      \
    const device T *b [[buffer(1)]],                                                      \
    device T *out [[buffer(2)]],                                                          \
    constant ElemBinaryParams &p [[buffer(3)]],                                           \
    uint gid [[thread_position_in_grid]]                                                  \
) {                                                                                       \
    dfm_elem_binary_impl<T, true>(a, b, out, p, gid);                                     \
}

DEFINE_ELEM_BINARY(bf16, bfloat)
DEFINE_ELEM_BINARY(f16,  half)
DEFINE_ELEM_BINARY(f32,  float)

template <typename T, bool INPLACE>
static void dfm_elem_unary_impl(
    const device T *in,
    device T *out,
    constant ElemUnaryParams &p,
    uint gid
) {
    if (gid >= p.total_elems) return;
    float v = INPLACE ? float(out[gid]) : float(in[gid]);
    float r = v;
    switch (p.op) {
        case 0u: r = v; break;
        case 1u: r = -v; break;
        case 2u: r = v / (1.0f + exp(-v)); break;
        case 3u: r = 1.0f / (1.0f + exp(-v)); break;
        case 4u: r = exp(v); break;
        case 5u: r = rsqrt(v); break;
        case 6u: r = (isnan(v)) ? NAN : max(v, 0.0f); break;
        case 7u: {
            float c = 0.7978845608028654f * (v + 0.044715f * v * v * v);
            r = 0.5f * v * (1.0f + tanh(c));
            break;
        }
        case 8u: r = fabs(v); break;
        case 9u: r = sqrt(v); break;
        default: r = v; break;
    }
    out[gid] = T(r);
}

#define DEFINE_ELEM_UNARY(SFX, T)                                                         \
kernel void dfm_m4_elem_unary_##SFX(                                                      \
    const device T *in [[buffer(0)]],                                                     \
    device T *out [[buffer(1)]],                                                          \
    constant ElemUnaryParams &p [[buffer(2)]],                                            \
    uint gid [[thread_position_in_grid]]                                                  \
) {                                                                                       \
    dfm_elem_unary_impl<T, false>(in, out, p, gid);                                       \
}                                                                                         \
kernel void dfm_m4_elem_unary_##SFX##_inplace(                                            \
    const device T *in [[buffer(0)]],                                                     \
    device T *out [[buffer(1)]],                                                          \
    constant ElemUnaryParams &p [[buffer(2)]],                                            \
    uint gid [[thread_position_in_grid]]                                                  \
) {                                                                                       \
    dfm_elem_unary_impl<T, true>(in, out, p, gid);                                        \
}

DEFINE_ELEM_UNARY(bf16, bfloat)
DEFINE_ELEM_UNARY(f16,  half)
DEFINE_ELEM_UNARY(f32,  float)

inline bfloat dfm_i64_to_bf16(long v) {
    if (v == 0L) return bfloat(0.0f);
    bool neg = (v < 0L);
    ulong mag = neg ? (0ul - ulong(v)) : ulong(v);
    uint msb = 63u - uint(clz(mag));
    uint exp_b = 127u + msb;
    uint frac;
    if (msb <= 7u) {
        frac = uint((mag << (7u - msb)) & 0x7Ful);
    } else {
        uint shift = msb - 7u;
        ulong mant = mag >> shift;
        ulong rem = mag & ((1ul << shift) - 1ul);
        ulong half_ulp = 1ul << (shift - 1u);
        if (rem > half_ulp || (rem == half_ulp && ((mant & 1ul) != 0ul))) {
            mant += 1ul;
            if (mant >= 256ul) {
                mant >>= 1;
                exp_b += 1u;
            }
        }
        frac = uint(mant & 0x7Ful);
    }
    ushort bits = ushort((neg ? 0x8000u : 0u) | (exp_b << 7) | frac);
    return as_type<bfloat>(bits);
}

kernel void dfm_m4_cast(
    const device uchar *in [[buffer(0)]],
    device uchar *out [[buffer(1)]],
    constant CastParams &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.total_elems) return;
    float fv = 0.0f;
    long iv = 0;
    bool is_int_src = (p.src_code >= 3u);
    switch (p.src_code) {
        case 0u: fv = float(reinterpret_cast<const device bfloat *>(in)[gid]); break;
        case 1u: fv = float(reinterpret_cast<const device half *>(in)[gid]); break;
        case 2u: fv = reinterpret_cast<const device float *>(in)[gid]; break;
        case 3u: iv = long(reinterpret_cast<const device int *>(in)[gid]); fv = float(iv); break;
        case 4u: iv = reinterpret_cast<const device long *>(in)[gid]; fv = float(iv); break;
        case 5u: iv = long(in[gid]); fv = float(iv); break;
        case 6u: iv = long(reinterpret_cast<const device uint *>(in)[gid]); fv = float(iv); break;
        default: break;
    }
    switch (p.dst_code) {
        case 0u:
            reinterpret_cast<device bfloat *>(out)[gid] = is_int_src ? dfm_i64_to_bf16(iv) : bfloat(fv);
            break;
        case 1u: reinterpret_cast<device half *>(out)[gid] = half(fv); break;
        case 2u: reinterpret_cast<device float *>(out)[gid] = fv; break;
        case 3u: {
            int out_i;
            if (is_int_src) {
                out_i = int(iv);
            } else if (isnan(fv)) {
                out_i = 0;
            } else if (fv <= -2147483648.0f) {
                out_i = (-2147483647 - 1);
            } else if (fv >= 2147483648.0f) {
                out_i = 2147483647;
            } else {
                out_i = int(fv);
            }
            reinterpret_cast<device int *>(out)[gid] = out_i;
            break;
        }
        case 4u: {
            long out_l;
            if (is_int_src) {
                out_l = iv;
            } else if (isnan(fv)) {
                out_l = 0L;
            } else if (fv <= -9223372036854775808.0f) {
                out_l = (-9223372036854775807L - 1L);
            } else if (fv >= 9223372036854775808.0f) {
                out_l = 9223372036854775807L;
            } else {
                out_l = long(fv);
            }
            reinterpret_cast<device long *>(out)[gid] = out_l;
            break;
        }
        case 5u: {
            uchar out_u8;
            if (is_int_src) {
                out_u8 = uchar(iv);
            } else if (isnan(fv) || fv <= 0.0f) {
                out_u8 = uchar(0);
            } else if (fv >= 256.0f) {
                out_u8 = uchar(255);
            } else {
                out_u8 = uchar(fv);
            }
            out[gid] = out_u8;
            break;
        }
        case 6u: {
            uint out_u32;
            if (is_int_src) {
                out_u32 = uint(iv);
            } else if (isnan(fv) || fv <= 0.0f) {
                out_u32 = 0u;
            } else if (fv >= 4294967296.0f) {
                out_u32 = 0xFFFFFFFFu;
            } else {
                out_u32 = uint(fv);
            }
            reinterpret_cast<device uint *>(out)[gid] = out_u32;
            break;
        }
        default: break;
    }
}

inline bool dfm_arg_better_f32(float rv, long ri, float lv, long li, bool is_min, bool tie_high) {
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

inline bool dfm_arg_better_i64(long rv, long ri, long lv, long li, bool is_min, bool tie_high) {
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
 * Dedicated Minimal-Register W4 Decode GEMV (M=1, group_size=64, 2 SG/TG)
 * ========================================================================= */

template <typename T, bool INPLACE>
static void dfm_qmm_w4_gemv_g64_impl(
    const device T *x,
    const device uint *w_packed,
    const device T *scales,
    const device T *biases,
    const device T *res,
    device T *out,
    constant QmmParams &p,
    uint tgid_x,
    uint sid,
    uint lid
) {
    uint r0 = tgid_x * 2u + sid;
    if (r0 >= p.N) return;

    uint K = p.K;
    uint num_groups = K >> 6;
    uint k_quads = K >> 5;
    bool has_bias = (p.has_bias != 0u);

    const device uint4 *w4 = reinterpret_cast<const device uint4 *>(w_packed + ulong(r0) * (K >> 3));
    const device T *s_r = scales + ulong(r0) * num_groups;
    const device T *b_r = has_bias ? (biases + ulong(r0) * num_groups) : s_r;
    using Vec4 = vec<T, 4>;
    const device Vec4 *x4 = reinterpret_cast<const device Vec4 *>(x);

    float4 acc4 = float4(0.0f);
    if (has_bias) {
        for (uint q = lid; q < k_quads; q += 32u) {
            uint g = q >> 1;
            float sc = float(s_r[g]);
            float bi = float(b_r[g]);
            uint4 wd = w4[q];
            uint xb = q << 3;

            #define DFM_G64_AFF(W, OFF) do {                                                \
                ushort lo_ = ushort(W);                                                     \
                ushort hi_ = ushort((W) >> 16);                                             \
                float4 q0_ = float4(lo_ & 0xFu, (lo_ >> 4) & 0xFu, (lo_ >> 8) & 0xFu, lo_ >> 12); \
                float4 q1_ = float4(hi_ & 0xFu, (hi_ >> 4) & 0xFu, (hi_ >> 8) & 0xFu, hi_ >> 12); \
                acc4 = fma(float4(x4[xb + (OFF)]), fma(q0_, sc, bi), acc4);                 \
                acc4 = fma(float4(x4[xb + (OFF) + 1u]), fma(q1_, sc, bi), acc4);            \
            } while (0)
            DFM_G64_AFF(wd.x, 0u);
            DFM_G64_AFF(wd.y, 2u);
            DFM_G64_AFF(wd.z, 4u);
            DFM_G64_AFF(wd.w, 6u);
            #undef DFM_G64_AFF
        }
    } else {
        for (uint q = lid; q < k_quads; q += 32u) {
            uint g = q >> 1;
            float sc = float(s_r[g]);
            uint4 wd = w4[q];
            uint xb = q << 3;

            #define DFM_G64_SYM(W, OFF) do {                                                \
                ushort lo_ = ushort(W);                                                     \
                ushort hi_ = ushort((W) >> 16);                                             \
                float4 q0_ = float4(int(lo_ & 0xFu) - 8, int((lo_ >> 4) & 0xFu) - 8, int((lo_ >> 8) & 0xFu) - 8, int(lo_ >> 12) - 8); \
                float4 q1_ = float4(int(hi_ & 0xFu) - 8, int((hi_ >> 4) & 0xFu) - 8, int((hi_ >> 8) & 0xFu) - 8, int(hi_ >> 12) - 8); \
                acc4 = fma(float4(x4[xb + (OFF)]), q0_ * sc, acc4);                         \
                acc4 = fma(float4(x4[xb + (OFF) + 1u]), q1_ * sc, acc4);                    \
            } while (0)
            DFM_G64_SYM(wd.x, 0u);
            DFM_G64_SYM(wd.y, 2u);
            DFM_G64_SYM(wd.z, 4u);
            DFM_G64_SYM(wd.w, 6u);
            #undef DFM_G64_SYM
        }
    }

    float acc = simd_sum((acc4.x + acc4.y) + (acc4.z + acc4.w));
    if (lid == 0u) {
        if constexpr (INPLACE) {
            acc += float(out[r0]);
        } else if (p.epilogue == 1u) {
            acc += float(res[r0]);
        }
        out[r0] = T(acc);
    }
}

#define DEFINE_W4_GEMV_G64(SFX, T)                                                        \
kernel void dfm_m4_qmm_w4_gemv_g64_##SFX(                                                 \
    const device T *x [[buffer(0)]],                                                      \
    const device uint *w [[buffer(1)]],                                                   \
    const device T *s [[buffer(2)]],                                                      \
    const device T *b [[buffer(3)]],                                                      \
    const device T *res [[buffer(4)]],                                                    \
    device T *out [[buffer(5)]],                                                          \
    constant QmmParams &p [[buffer(6)]],                                                  \
    uint tgid_x [[threadgroup_position_in_grid]],                                         \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    dfm_qmm_w4_gemv_g64_impl<T, false>(x, w, s, b, res, out, p, tgid_x, sid, lid);        \
}                                                                                         \
kernel void dfm_m4_qmm_w4_gemv_g64_##SFX##_inplace(                                       \
    const device T *x [[buffer(0)]],                                                      \
    const device uint *w [[buffer(1)]],                                                   \
    const device T *s [[buffer(2)]],                                                      \
    const device T *b [[buffer(3)]],                                                      \
    const device T *res [[buffer(4)]],                                                    \
    device T *out [[buffer(5)]],                                                          \
    constant QmmParams &p [[buffer(6)]],                                                  \
    uint tgid_x [[threadgroup_position_in_grid]],                                         \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    dfm_qmm_w4_gemv_g64_impl<T, true>(x, w, s, b, res, out, p, tgid_x, sid, lid);         \
}

DEFINE_W4_GEMV_G64(bf16, bfloat)
DEFINE_W4_GEMV_G64(f16,  half)
