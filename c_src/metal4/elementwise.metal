#include "dfm_m4_common.h"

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
                float4 a = silu_on_up ? u : g;
                float4 b = silu_on_up ? g : u;
                float4 sg = float4(Vec4(1.0f / (1.0f + exp(-a))));
                float4 si = float4(Vec4(a * sg));
                o4[r * dst4 + col4] = Vec4(si * b);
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
        float a = silu_on_up ? u : g;
        float b = silu_on_up ? g : u;
        float sg = float(T(1.0f / (1.0f + exp(-a))));
        float si = float(T(a * sg));
        out[r * p.dst_last + col] = T(si * b);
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

    if (p.bits == 3u) {
        uint k_words = (p.k_in * 3u) >> 5;
        uint blk32 = c_idx >> 1;
        ulong w_off = ulong(row) * k_words + ulong(blk32) * 3ul;
        uint v0, v1;
        if ((c_idx & 1u) == 0u) {
            uint w0 = packed[w_off];
            uint w1 = packed[w_off + 1ul];
            v0 = w0;
            v1 = (w0 >> 24) | (w1 << 8);
        } else {
            uint w1 = packed[w_off + 1ul];
            uint w2 = packed[w_off + 2ul];
            v0 = (w1 >> 16) | (w2 << 16);
            v1 = w2 >> 8;
        }
        float4 q0 = dfm_unpack_w3_lo4(v0);
        float4 q1 = dfm_unpack_w3_hi4(v0);
        float4 q2 = dfm_unpack_w3_lo4(v1);
        float4 q3 = dfm_unpack_w3_hi4(v1);
        float4 o0 = has_bias ? fma(q0, sc, bi) : ((q0 - 4.0f) * sc);
        float4 o1 = has_bias ? fma(q1, sc, bi) : ((q1 - 4.0f) * sc);
        float4 o2 = has_bias ? fma(q2, sc, bi) : ((q2 - 4.0f) * sc);
        float4 o3 = has_bias ? fma(q3, sc, bi) : ((q3 - 4.0f) * sc);
        dst[dst_off + 0]  = T(o0.x); dst[dst_off + 1]  = T(o0.y); dst[dst_off + 2]  = T(o0.z); dst[dst_off + 3]  = T(o0.w);
        dst[dst_off + 4]  = T(o1.x); dst[dst_off + 5]  = T(o1.y); dst[dst_off + 6]  = T(o1.z); dst[dst_off + 7]  = T(o1.w);
        dst[dst_off + 8]  = T(o2.x); dst[dst_off + 9]  = T(o2.y); dst[dst_off + 10] = T(o2.z); dst[dst_off + 11] = T(o2.w);
        dst[dst_off + 12] = T(o3.x); dst[dst_off + 13] = T(o3.y); dst[dst_off + 14] = T(o3.z); dst[dst_off + 15] = T(o3.w);
    } else if (p.bits == 4u) {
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
    } else if (p.bits == 6u) {
        uint k_words = (p.k_in * 6u) >> 5;
        ulong w_off = ulong(row) * k_words + ulong(c_idx) * 3ul;
        uint v0, v1, v2, v3;
        dfm_split_3words_to_4x24(packed[w_off], packed[w_off + 1ul], packed[w_off + 2ul], v0, v1, v2, v3);
        float4 q0 = dfm_unpack_w6_4(v0);
        float4 q1 = dfm_unpack_w6_4(v1);
        float4 q2 = dfm_unpack_w6_4(v2);
        float4 q3 = dfm_unpack_w6_4(v3);
        float4 o0 = has_bias ? fma(q0, sc, bi) : ((q0 - 32.0f) * sc);
        float4 o1 = has_bias ? fma(q1, sc, bi) : ((q1 - 32.0f) * sc);
        float4 o2 = has_bias ? fma(q2, sc, bi) : ((q2 - 32.0f) * sc);
        float4 o3 = has_bias ? fma(q3, sc, bi) : ((q3 - 32.0f) * sc);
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
        case 6u: {
            float sg = float(T(1.0f / (1.0f + exp(-va))));
            float si = float(T(va * sg));
            r = si * vb;
            break;
        }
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
        case 2u: {
            float sg = float(T(1.0f / (1.0f + exp(-v))));
            r = v * sg;
            break;
        }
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
        case 10u: {
            float dv = float(T(as_type<float>(p.pad0)));
            float sc = float(T(v / dv));
            float sg = float(T(1.0f / (1.0f + exp(-sc))));
            r = sc * sg;
            break;
        }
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

/* =========================================================================
 * Gated Group Mean: out[m, d] = mean_g(sigmoid(w[m, g, d]) * x[m, g, d])
 * ========================================================================= */

template <typename T>
static void dfm_gated_group_mean_impl(
    const device T *w_in,
    const device T *x_in,
    device T *out,
    constant GatedGroupMeanParams &p,
    uint2 tgid,
    uint2 grid_sz,
    uint tid
) {
    uint col = (tgid.x * 128u + tid) * 4u;
    uint D = p.D;
    if (col >= D) return;

    uint M = p.M;
    uint G = p.G;
    bool round_inter = (p.flags & 1u) != 0u;
    bool out_mean = (p.flags & 2u) != 0u;
    float out_div = out_mean ? float(T(as_type<float>(p.out_div_bits))) : 1.0f;

    ulong align_mask = ulong(sizeof(T) * 4u) - 1ul;
    bool vec_ok = ((D & 3u) == 0u) && (col + 4u <= D) &&
                  ((ulong(w_in) & align_mask) == 0ul) &&
                  ((ulong(x_in) & align_mask) == 0ul) &&
                  ((ulong(out) & align_mask) == 0ul);
    using Vec4 = vec<T, 4>;

    for (ulong m = ulong(tgid.y); m < ulong(M); m += ulong(grid_sz.y)) {
        ulong base_g = m * ulong(G) * ulong(D) + ulong(col);
        ulong o_off = m * ulong(D) + ulong(col);
        if (vec_ok) {
            float4 acc = float4(0.0f);
            for (uint g = 0u; g < G; g++) {
                ulong off = base_g + ulong(g) * ulong(D);
                float4 wv = float4(*reinterpret_cast<const device Vec4 *>(w_in + off));
                float4 xv = float4(*reinterpret_cast<const device Vec4 *>(x_in + off));
                float4 sv = float4(1.0f) / (float4(1.0f) + exp(-wv));
                if (round_inter) {
                    sv = float4(Vec4(sv));
                    float4 pv = float4(Vec4(sv * xv));
                    acc += pv;
                } else {
                    acc = fma(sv, xv, acc);
                }
            }
            if (out_mean) {
                if (round_inter) acc = float4(Vec4(acc));
                acc = acc / out_div;
            }
            *reinterpret_cast<device Vec4 *>(out + o_off) = Vec4(acc);
        } else {
            for (uint j = 0u; j < 4u; j++) {
                uint c = col + j;
                if (c < D) {
                    float acc = 0.0f;
                    for (uint g = 0u; g < G; g++) {
                        ulong off = base_g + ulong(g) * ulong(D) + ulong(j);
                        float wv = float(w_in[off]);
                        float xv = float(x_in[off]);
                        float sv = 1.0f / (1.0f + exp(-wv));
                        if (round_inter) {
                            sv = float(T(sv));
                            acc += float(T(sv * xv));
                        } else {
                            acc = fma(sv, xv, acc);
                        }
                    }
                    if (out_mean) {
                        if (round_inter) acc = float(T(acc));
                        acc = acc / out_div;
                    }
                    out[o_off + ulong(j)] = T(acc);
                }
            }
        }
    }
}

#define DEFINE_GATED_GROUP_MEAN(SFX, T)                                                   \
kernel void dfm_m4_gated_group_mean_##SFX(                                                \
    const device T *w_in [[buffer(0)]],                                                   \
    const device T *x_in [[buffer(1)]],                                                   \
    device T *out [[buffer(2)]],                                                          \
    constant GatedGroupMeanParams &p [[buffer(3)]],                                       \
    uint2 tgid [[threadgroup_position_in_grid]],                                          \
    uint2 grid_sz [[threadgroups_per_grid]],                                              \
    uint tid [[thread_index_in_threadgroup]]                                              \
) {                                                                                       \
    dfm_gated_group_mean_impl<T>(w_in, x_in, out, p, tgid, grid_sz, tid);                 \
}

DEFINE_GATED_GROUP_MEAN(bf16, bfloat)
DEFINE_GATED_GROUP_MEAN(f16,  half)
DEFINE_GATED_GROUP_MEAN(f32,  float)

/* =========================================================================
 * Broadcast Gated Residual Add: out[m, g, d] = base[m, g, d] + src[m, d] * act(s[m, off+g])
 * ========================================================================= */

template <typename T, bool INPLACE>
static void dfm_bcast_gated_add_impl(
    const device T *base,
    const device T *src,
    const device T *scale_src,
    device T *out,
    constant BcastGatedAddParams &p,
    uint2 tgid,
    uint2 grid_sz,
    uint tid
) {
    uint col = (tgid.x * 128u + tid) * 4u;
    uint D = p.D;
    if (col >= D) return;

    uint M = p.M;
    uint G = p.G;
    uint s_stride = p.s_stride;
    uint s_off = p.s_off;
    uint act_mode = p.act_mode;
    bool round_act = (p.flags & 1u) != 0u;
    float s_div = (act_mode == 1u)
        ? (round_act ? float(T(as_type<float>(p.scale_div_bits))) : as_type<float>(p.scale_div_bits))
        : 1.0f;
    float s_mul = (act_mode == 1u)
        ? (round_act ? float(T(as_type<float>(p.scale_mul_bits))) : as_type<float>(p.scale_mul_bits))
        : 1.0f;

    ulong align_mask = ulong(sizeof(T) * 4u) - 1ul;
    bool vec_ok = ((D & 3u) == 0u) && (col + 4u <= D) &&
                  ((ulong(src) & align_mask) == 0ul) &&
                  ((ulong(out) & align_mask) == 0ul) &&
                  (INPLACE || ((ulong(base) & align_mask) == 0ul));
    using Vec4 = vec<T, 4>;

    for (ulong m = ulong(tgid.y); m < ulong(M); m += ulong(grid_sz.y)) {
        ulong s_base = m * ulong(s_stride) + ulong(s_off);
        ulong src_off = m * ulong(D) + ulong(col);
        ulong bg_base = m * ulong(G) * ulong(D) + ulong(col);

        if (vec_ok) {
            float4 sv = float4(*reinterpret_cast<const device Vec4 *>(src + src_off));
            for (uint g = 0u; g < G; g++) {
                float gv = float(scale_src[s_base + ulong(g)]);
                if (act_mode == 1u) {
                    float sc = round_act ? float(T(gv / s_div)) : (gv / s_div);
                    float sg = 1.0f / (1.0f + exp(-sc));
                    if (round_act) sg = float(T(sg));
                    gv = s_mul * sg;
                    if (round_act) gv = float(T(gv));
                }
                ulong off = bg_base + ulong(g) * ulong(D);
                float4 bv = INPLACE
                    ? float4(*reinterpret_cast<const device Vec4 *>(out + off))
                    : float4(*reinterpret_cast<const device Vec4 *>(base + off));
                float4 prod = round_act ? float4(Vec4(sv * gv)) : (sv * gv);
                *reinterpret_cast<device Vec4 *>(out + off) = Vec4(bv + prod);
            }
        } else {
            for (uint g = 0u; g < G; g++) {
                float gv = float(scale_src[s_base + ulong(g)]);
                if (act_mode == 1u) {
                    float sc = round_act ? float(T(gv / s_div)) : (gv / s_div);
                    float sg = 1.0f / (1.0f + exp(-sc));
                    if (round_act) sg = float(T(sg));
                    gv = s_mul * sg;
                    if (round_act) gv = float(T(gv));
                }
                ulong off = bg_base + ulong(g) * ulong(D);
                for (uint j = 0u; j < 4u; j++) {
                    if (col + j < D) {
                        float sv = float(src[src_off + ulong(j)]);
                        float bv = INPLACE ? float(out[off + ulong(j)]) : float(base[off + ulong(j)]);
                        float prod = round_act ? float(T(sv * gv)) : (sv * gv);
                        out[off + ulong(j)] = T(bv + prod);
                    }
                }
            }
        }
    }
}

#define DEFINE_BCAST_GATED_ADD(SFX, T)                                                    \
kernel void dfm_m4_bcast_gated_add_##SFX(                                                 \
    const device T *base [[buffer(0)]],                                                   \
    const device T *src [[buffer(1)]],                                                    \
    const device T *scale_src [[buffer(2)]],                                              \
    device T *out [[buffer(3)]],                                                          \
    constant BcastGatedAddParams &p [[buffer(4)]],                                        \
    uint2 tgid [[threadgroup_position_in_grid]],                                          \
    uint2 grid_sz [[threadgroups_per_grid]],                                              \
    uint tid [[thread_index_in_threadgroup]]                                              \
) {                                                                                       \
    dfm_bcast_gated_add_impl<T, false>(base, src, scale_src, out, p, tgid, grid_sz, tid); \
}                                                                                         \
kernel void dfm_m4_bcast_gated_add_##SFX##_inplace(                                       \
    const device T *base [[buffer(0)]],                                                   \
    const device T *src [[buffer(1)]],                                                    \
    const device T *scale_src [[buffer(2)]],                                              \
    device T *out [[buffer(3)]],                                                          \
    constant BcastGatedAddParams &p [[buffer(4)]],                                        \
    uint2 tgid [[threadgroup_position_in_grid]],                                          \
    uint2 grid_sz [[threadgroups_per_grid]],                                              \
    uint tid [[thread_index_in_threadgroup]]                                              \
) {                                                                                       \
    dfm_bcast_gated_add_impl<T, true>(base, src, scale_src, out, p, tgid, grid_sz, tid);  \
}

DEFINE_BCAST_GATED_ADD(bf16, bfloat)
DEFINE_BCAST_GATED_ADD(f16,  half)
DEFINE_BCAST_GATED_ADD(f32,  float)

/* =========================================================================
 * Fused Broadcast Gated Residual Add + Grouped RMSNorm (Single Pass Over h)
 *   h_out[m, g, d]    = T(base[m, g, d] + src[m, d] * act(scale_src[m, s_off + g]))
 *   norm_out[m, g, d] = RMSNorm_d(h_out[m, g, :], gamma[row % gamma_groups, :])
 * ========================================================================= */

template <typename T, bool INPLACE>
static void dfm_bcast_gated_add_rms_norm_impl(
    const device T *base,
    const device T *src,
    const device T *scale_src,
    const device T *gamma,
    device T *h_out,
    device T *norm_out,
    constant BcastGatedAddRmsNormParams &p,
    threadgroup float *sm_sq,
    uint row_idx,
    uint tid,
    uint sid,
    uint lid
) {
    uint G = p.G;
    ulong total_rows = ulong(p.M) * ulong(G);
    if (ulong(row_idx) >= total_rows) return;

    uint m = row_idx / G;
    uint g = row_idx - m * G;
    uint D = p.D;

    bool round_act = (p.flags & 1u) != 0u;
    bool has_gamma = (p.flags & 2u) != 0u;
    bool cbg = (p.flags & 4u) != 0u;
    bool round_shift = (p.flags & 8u) != 0u;

    float gv = float(scale_src[ulong(m) * ulong(p.s_stride) + ulong(p.s_off + g)]);
    if (p.act_mode == 1u) {
        float s_div = round_act ? float(T(as_type<float>(p.scale_div_bits))) : as_type<float>(p.scale_div_bits);
        float s_mul = round_act ? float(T(as_type<float>(p.scale_mul_bits))) : as_type<float>(p.scale_mul_bits);
        float sc = round_act ? float(T(gv / s_div)) : (gv / s_div);
        float sg = 1.0f / (1.0f + exp(-sc));
        if (round_act) sg = float(T(sg));
        gv = s_mul * sg;
        if (round_act) gv = float(T(gv));
    }

    float eps = as_type<float>(p.eps_bits);
    float denom = as_type<float>(p.denom_bits);
    float g_shift = as_type<float>(p.gamma_shift_bits);

    ulong h_off = ulong(row_idx) * ulong(D);
    ulong src_off = ulong(m) * ulong(D);
    device T *h_row = h_out + h_off;
    device T *n_row = norm_out + h_off;
    const device T *b_row = INPLACE ? nullptr : (base + h_off);
    const device T *s_row = src + src_off;
    const device T *g_row = has_gamma ? (gamma + ulong(row_idx % p.gamma_groups) * ulong(D)) : nullptr;

    constexpr ulong k_vec4_mask = ulong(alignof(vec<T, 4>)) - 1ul;
    bool vec4_ok = ((D & 3u) == 0u) &&
                   ((ulong(h_row) & k_vec4_mask) == 0ul) &&
                   ((ulong(n_row) & k_vec4_mask) == 0ul) &&
                   ((ulong(s_row) & k_vec4_mask) == 0ul) &&
                   (INPLACE || ((ulong(b_row) & k_vec4_mask) == 0ul)) &&
                   (!has_gamma || ((ulong(g_row) & k_vec4_mask) == 0ul));

    /* Minimal-register zero-alloca fast path for D <= 2048 (<= 2 Vec4s/thread). */
    if (vec4_ok && D <= 2048u) {
        using Vec4 = vec<T, 4>;
        uint cols4 = D >> 2;
        device Vec4 *h4 = reinterpret_cast<device Vec4 *>(h_row);
        device Vec4 *n4 = reinterpret_cast<device Vec4 *>(n_row);
        const device Vec4 *b4 = INPLACE ? nullptr : reinterpret_cast<const device Vec4 *>(b_row);
        const device Vec4 *s4 = reinterpret_cast<const device Vec4 *>(s_row);
        const device Vec4 *g4 = has_gamma ? reinterpret_cast<const device Vec4 *>(g_row) : nullptr;

        float4 r0 = float4(0.0f);
        float4 r1 = float4(0.0f);
        float sq = 0.0f;

        if (tid < cols4) {
            float4 bv = INPLACE ? float4(h4[tid]) : float4(b4[tid]);
            float4 sv = float4(s4[tid]);
            float4 prod = round_act ? float4(Vec4(sv * gv)) : (sv * gv);
            Vec4 ht = Vec4(bv + prod);
            h4[tid] = ht;
            r0 = float4(ht);
            sq = fma(r0.x, r0.x, fma(r0.y, r0.y, fma(r0.z, r0.z, r0.w * r0.w)));
        }
        uint c1 = tid + 256u;
        if (c1 < cols4) {
            float4 bv = INPLACE ? float4(h4[c1]) : float4(b4[c1]);
            float4 sv = float4(s4[c1]);
            float4 prod = round_act ? float4(Vec4(sv * gv)) : (sv * gv);
            Vec4 ht = Vec4(bv + prod);
            h4[c1] = ht;
            r1 = float4(ht);
            sq = fma(r1.x, r1.x, fma(r1.y, r1.y, fma(r1.z, r1.z, fma(r1.w, r1.w, sq))));
        }

        float inv_rms = dfm_rms_norm_inv_rms_sg<8u>(sq, sm_sq, sid, lid, denom, eps);

        if (tid < cols4) {
            n4[tid] = dfm_rms_norm_apply_vec4<T>(r0, inv_rms, g4, tid, has_gamma, cbg, g_shift, round_shift);
        }
        if (c1 < cols4) {
            n4[c1] = dfm_rms_norm_apply_vec4<T>(r1, inv_rms, g4, c1, has_gamma, cbg, g_shift, round_shift);
        }
        return;
    }

    /* General arbitrary-D 2-pass fallback (handles D > 2048 or unaligned pointers). */
    float sq = 0.0f;
    for (ulong c = ulong(tid); c < ulong(D); c += 256ul) {
        float bv = INPLACE ? float(h_row[c]) : float(b_row[c]);
        float sv = float(s_row[c]);
        float prod = round_act ? float(T(sv * gv)) : (sv * gv);
        T ht = T(bv + prod);
        h_row[c] = ht;
        float hv = float(ht);
        sq = fma(hv, hv, sq);
    }
    float inv_rms = dfm_rms_norm_inv_rms_sg<8u>(sq, sm_sq, sid, lid, denom, eps);
    for (ulong c = ulong(tid); c < ulong(D); c += 256ul) {
        float nv = float(h_row[c]) * inv_rms;
        if (has_gamma) {
            if (cbg) nv = float(T(nv));
            float gam = float(g_row[c]);
            if (g_shift != 0.0f) {
                gam += g_shift;
                if (round_shift) gam = float(T(gam));
            }
            nv *= gam;
        }
        n_row[c] = T(nv);
    }
}

#define DEFINE_BCAST_GATED_ADD_RMS_NORM(SFX, T)                                           \
kernel void dfm_m4_bcast_gated_add_rms_norm_##SFX(                                        \
    const device T *base [[buffer(0)]],                                                   \
    const device T *src [[buffer(1)]],                                                    \
    const device T *scale_src [[buffer(2)]],                                              \
    const device T *gamma [[buffer(3)]],                                                  \
    device T *h_out [[buffer(4)]],                                                        \
    device T *norm_out [[buffer(5)]],                                                     \
    constant BcastGatedAddRmsNormParams &p [[buffer(6)]],                                 \
    uint row_idx [[threadgroup_position_in_grid]],                                        \
    uint tid [[thread_index_in_threadgroup]],                                             \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    threadgroup float sm_sq[8];                                                           \
    dfm_bcast_gated_add_rms_norm_impl<T, false>(                                          \
        base, src, scale_src, gamma, h_out, norm_out, p, sm_sq, row_idx, tid, sid, lid    \
    );                                                                                    \
}                                                                                         \
kernel void dfm_m4_bcast_gated_add_rms_norm_##SFX##_inplace(                              \
    const device T *base [[buffer(0)]],                                                   \
    const device T *src [[buffer(1)]],                                                    \
    const device T *scale_src [[buffer(2)]],                                              \
    const device T *gamma [[buffer(3)]],                                                  \
    device T *h_out [[buffer(4)]],                                                        \
    device T *norm_out [[buffer(5)]],                                                     \
    constant BcastGatedAddRmsNormParams &p [[buffer(6)]],                                 \
    uint row_idx [[threadgroup_position_in_grid]],                                        \
    uint tid [[thread_index_in_threadgroup]],                                             \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    threadgroup float sm_sq[8];                                                           \
    dfm_bcast_gated_add_rms_norm_impl<T, true>(                                           \
        base, src, scale_src, gamma, h_out, norm_out, p, sm_sq, row_idx, tid, sid, lid    \
    );                                                                                    \
}

DEFINE_BCAST_GATED_ADD_RMS_NORM(bf16, bfloat)
DEFINE_BCAST_GATED_ADD_RMS_NORM(f16,  half)
DEFINE_BCAST_GATED_ADD_RMS_NORM(f32,  float)

/* =========================================================================
 * Split-K Partial Reduction: out[i] = T(sum_{s=0..split_k-1} part[s, i] (+ res[i]))
 * ========================================================================= */

template <typename T, bool INPLACE>
static void dfm_splitk_reduce_impl(
    const device float *part,
    const device T *res,
    device T *out,
    constant SplitkReduceParams &p,
    uint gid
) {
    uint total = p.total_elems;
    uint sk = p.split_k;
    ulong idx = ulong(gid) * 4ul;
    if (idx >= ulong(total)) return;

    bool has_res = INPLACE || (p.epilogue == 1u);
    bool vec_ok = ((total & 3u) == 0u) && (idx + 4ul <= ulong(total)) &&
                  ((ulong(part) & 15ul) == 0ul) &&
                  ((ulong(out) & 7ul) == 0ul) &&
                  (!has_res || INPLACE || ((ulong(res) & 7ul) == 0ul));
    using Vec4 = vec<T, 4>;

    if (vec_ok) {
        float4 acc = float4(0.0f);
        ulong tot4 = ulong(total) >> 2;
        ulong i4 = idx >> 2;
        const device float4 *p4 = reinterpret_cast<const device float4 *>(part);
        for (uint s = 0u; s < sk; s++) {
            acc += p4[ulong(s) * tot4 + i4];
        }
        if constexpr (INPLACE) {
            acc += float4(*reinterpret_cast<const device Vec4 *>(out + idx));
        } else if (has_res) {
            acc += float4(*reinterpret_cast<const device Vec4 *>(res + idx));
        }
        *reinterpret_cast<device Vec4 *>(out + idx) = Vec4(acc);
    } else {
        for (uint j = 0u; j < 4u; j++) {
            ulong c = idx + ulong(j);
            if (c < ulong(total)) {
                float acc = 0.0f;
                for (uint s = 0u; s < sk; s++) {
                    acc += part[ulong(s) * ulong(total) + c];
                }
                if constexpr (INPLACE) {
                    acc += float(out[c]);
                } else if (has_res) {
                    acc += float(res[c]);
                }
                out[c] = T(acc);
            }
        }
    }
}

#define DEFINE_SPLITK_REDUCE(SFX, T)                                                      \
kernel void dfm_m4_splitk_reduce_##SFX(                                                   \
    const device float *part [[buffer(0)]],                                               \
    const device T *res [[buffer(1)]],                                                    \
    device T *out [[buffer(2)]],                                                          \
    constant SplitkReduceParams &p [[buffer(3)]],                                         \
    uint gid [[thread_position_in_grid]]                                                  \
) {                                                                                       \
    dfm_splitk_reduce_impl<T, false>(part, res, out, p, gid);                             \
}                                                                                         \
kernel void dfm_m4_splitk_reduce_##SFX##_inplace(                                         \
    const device float *part [[buffer(0)]],                                               \
    const device T *res [[buffer(1)]],                                                    \
    device T *out [[buffer(2)]],                                                          \
    constant SplitkReduceParams &p [[buffer(3)]],                                         \
    uint gid [[thread_position_in_grid]]                                                  \
) {                                                                                       \
    dfm_splitk_reduce_impl<T, true>(part, res, out, p, gid);                              \
}

DEFINE_SPLITK_REDUCE(bf16, bfloat)
DEFINE_SPLITK_REDUCE(f16,  half)

static inline bfloat dfm_i64_to_bf16(long v) {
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
